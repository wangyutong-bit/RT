import json
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal

import yaml


@dataclass(frozen=True)
class Trainer:
    """配置 RT-DETRv2 的训练或评估，并将每次运行记录保存到独立目录。"""

    # eval 只使用 val2017。train 使用 train2017，并在每轮结束后评估 val2017。
    mode: Literal["eval", "train"] = "eval"
    # 使用 nvidia-smi 中的物理卡号。单卡时也要保留元组末尾的逗号，例如 (2,)。
    gpu_ids: tuple[int, ...] = (2,)

    # COCO 根目录下应有 val2017 和 annotations，训练模式还使用 train2017。
    data_dir: str | Path = "/home/learn/coco2017"
    config: str | Path = "configs/rtdetrv2/rtdetrv2_r50vd_6x_coco.yml"
    # 评估用 -r 加载权重。新训练用 -t 从这份权重初始化。
    weights: str | Path = "weights/rtdetrv2_r50vd_6x_coco_ema.pth"
    # 续训时传入之前的完整 checkpoint，例如某次运行目录下的 last.pth。
    resume: str | Path | None = None

    # 每次启动在此目录下新建一个带时间戳的子目录。
    output_root: str | Path = "output/runs"
    # batch size 是所有 GPU 的合计值，必须能被 GPU 数整除。
    train_batch_size: int = 4
    val_batch_size: int = 4
    # None 使用 YAML 里的总轮数。续训时，epochs 仍表示训练结束时的总轮数。
    epochs: int | None = None
    # None 使用 YAML 里的设置。imgsz 是正方形输入的边长。
    imgsz: int | None = None
    # 每个训练进程的数据加载子进程数，0 表示由当前进程加载。
    workers: int | None = None
    lr0: float | None = None
    weight_decay: float | None = None
    # 高级参数使用 YAML 的点号路径。上方专用参数优先。
    overrides: dict[str, object] = field(default_factory=dict)
    seed: int = 0
    # 训练时打开自动混合精度。
    use_amp: bool = True
    # 相对路径以项目根目录为基准，默认是 trainer.py 所在目录。
    project_dir: Path = Path(__file__).resolve().parent

    def _resize_overrides(self, config: Path) -> dict[str, object]:
        """同步调整 Resize、评估网格和训练的多尺度尺寸。"""
        if self.imgsz is None:
            return {}
        if self.imgsz <= 0 or self.imgsz % 32:
            raise ValueError("imgsz must be a positive multiple of 32")

        from src.core.yaml_utils import load_config

        cfg = load_config(str(config), cfg={})
        size = [self.imgsz, self.imgsz]
        updates: dict[str, object] = {"eval_spatial_size": size}
        splits = ("train", "val") if self.mode == "train" else ("val",)
        for split in splits:
            loader = f"{split}_dataloader"
            ops = cfg[loader]["dataset"]["transforms"]["ops"]
            resize = next((op for op in ops if op["type"] == "Resize"), None)
            if resize is None:
                raise ValueError(f"imgsz requires a Resize transform in {loader}")
            original_size = resize["size"]
            resize["size"] = size
            updates[f"{loader}.dataset.transforms.ops"] = ops

            scales = cfg[loader].get("collate_fn", {}).get("scales")
            if scales:
                original_side = original_size if isinstance(original_size, int) else original_size[0]
                ratio = self.imgsz / original_side
                # 保留原有的多尺度策略，按骨干网络步长将尺寸取整。
                updates[f"{loader}.collate_fn.scales"] = [
                    max(32, round(scale * ratio / 32) * 32) for scale in scales
                ]

        return updates

    def _command(self, run_dir: Path) -> list[str]:
        """检查数据路径和 batch size，并生成仓库训练入口的参数。"""
        project = self.project_dir.resolve()
        data = project / self.data_dir
        config = project / self.config
        checkpoint = project / (self.resume if self.resume is not None else self.weights)
        entry_point = project / "tools" / "train.py"

        if self.mode not in {"eval", "train"}:
            raise ValueError("mode must be 'eval' or 'train'")
        if not self.gpu_ids or min(self.gpu_ids) < 0 or len(set(self.gpu_ids)) != len(self.gpu_ids):
            raise ValueError("gpu_ids must contain distinct, non-negative GPU indices")
        if self.workers is not None and self.workers < 0:
            raise ValueError("workers must be non-negative")

        gpu_count = len(self.gpu_ids)
        splits = [("val", "val2017", self.val_batch_size)]
        if self.mode == "train":
            splits.insert(0, ("train", "train2017", self.train_batch_size))

        for path in (entry_point, config, checkpoint):
            if not path.is_file():
                raise FileNotFoundError(path)

        # 检测器权重已包含骨干网络参数，可跳过单独下载 ResNet 权重。
        overrides = {**self.overrides, **self._resize_overrides(config), "PResNet.pretrained": False}
        for split, folder, batch_size in splits:
            if batch_size <= 0 or batch_size % gpu_count:
                raise ValueError(f"{split}_batch_size must be positive and divisible by {gpu_count}")
            images = data / folder
            annotations = data / "annotations" / f"instances_{folder}.json"
            if not images.is_dir():
                raise FileNotFoundError(images)
            if not annotations.is_file():
                raise FileNotFoundError(annotations)

            loader = f"{split}_dataloader"
            # 用命令行覆盖数据路径，保留仓库 YAML 中的优化器和数据增强设置。
            overrides.update({
                f"{loader}.total_batch_size": batch_size,
                f"{loader}.dataset.img_folder": str(images),
                f"{loader}.dataset.ann_file": str(annotations),
            })
            if self.workers is not None:
                overrides[f"{loader}.num_workers"] = self.workers

        command = [sys.executable, "-u"]
        if gpu_count > 1:
            # 单机每张卡启动一个进程，由仓库按进程编号分配可见 GPU。
            # --tee 3 将各进程的 stdout 和 stderr 同时输出到终端和 workers 目录。
            command.extend([
                "-m", "torch.distributed.run",
                "--standalone", "--nnodes=1", f"--nproc-per-node={gpu_count}",
                "--log-dir", str(run_dir / "workers"), "--tee", "3",
            ])
        command.extend([
            str(entry_point), "-c", str(config), "--seed", str(self.seed),
            "--output-dir", str(run_dir), "--summary-dir", str(run_dir / "summary"),
        ])
        if self.mode == "eval":
            command.extend(["--test-only", "-r", str(checkpoint)])
        else:
            checkpoint_flag = "-r" if self.resume is not None else "-t"
            command.extend([checkpoint_flag, str(checkpoint)])
            if self.use_amp:
                command.append("--use-amp")
            # 每轮保留一个独立的完整 checkpoint，便于回溯和续训。
            overrides["checkpoint_freq"] = 1
            if self.epochs is not None:
                if self.epochs < 1:
                    raise ValueError("epochs must be positive")
                overrides["epoches"] = self.epochs
            if self.lr0 is not None:
                overrides["optimizer.lr"] = self.lr0
            if self.weight_decay is not None:
                overrides["optimizer.weight_decay"] = self.weight_decay

        # 仓库用 YAML 解析 -u，使用同一种格式传递浮点数、路径和列表。
        updates = [
            key + "=" + yaml.safe_dump(value, default_flow_style=True).strip().removesuffix("\n...")
            for key, value in overrides.items()
        ]
        return [*command, "-u", *updates]

    def run(self) -> int:
        """启动实验、保存日志，并返回训练进程的退出码。"""
        project = self.project_dir.resolve()
        started = datetime.now().astimezone()
        run_dir = project / self.output_root / f"{started:%Y%m%d_%H%M%S_%f}_{self.mode}"
        command = self._command(run_dir)
        run_dir.mkdir(parents=True)
        # 保存这次运行的 YAML 及其引用文件。命令行覆盖项记录在 run.json 中。
        shutil.copytree(project / "configs", run_dir / "configs")

        gpu_mask = ",".join(str(gpu) for gpu in self.gpu_ids)
        env = os.environ.copy()
        # 例如物理卡 (2, 3) 在子进程中依次映射为 cuda:0 和 cuda:1。
        env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu_mask, PYTHONUNBUFFERED="1")
        manifest = {
            "command": command,
            "cwd": str(project),
            "gpu_ids": list(self.gpu_ids),
            "python_version": sys.version,
            "started_at": started.isoformat(),
        }
        manifest_file = run_dir / "run.json"
        manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"Run directory: {run_dir}", flush=True)

        exit_code = 1
        try:
            # 终端实时显示进度，同时合并保留 stdout 和 stderr。
            with (run_dir / "console.log").open("w", encoding="utf-8", buffering=1) as log:
                with subprocess.Popen(
                    command, cwd=project, env=env, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                ) as process:
                    try:
                        assert process.stdout is not None
                        for line in process.stdout:
                            log.write(line)
                            print(line, end="", flush=True)
                        exit_code = process.wait()
                    except KeyboardInterrupt:
                        # Ctrl+C 后等待启动器结束，日志保留在本次运行目录中。
                        if process.poll() is None:
                            process.terminate()
                            try:
                                process.wait(timeout=20)
                            except subprocess.TimeoutExpired:
                                process.kill()
                        exit_code = 130
        finally:
            manifest["exit_code"] = exit_code
            manifest["finished_at"] = datetime.now().astimezone().isoformat()
            manifest_file.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

        return exit_code

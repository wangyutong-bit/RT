"""运行 RT-DETRv2 的 COCO 评估或训练。"""

from trainer import Trainer


if __name__ == "__main__":
    trainer = Trainer(
        # 任务和数据。eval 评估 val2017，train 运行训练并逐轮评估。
        mode="eval",
        data_dir="/home/learn/coco2017",
        config="configs/rtdetrv2/rtdetrv2_r50vd_6x_coco.yml",
        weights="weights/rtdetrv2_r50vd_6x_coco_ema.pth",
        # 续训时填之前运行的 last.pth 路径，优化器和学习率调度也会恢复。
        resume=None,

        # 填 nvidia-smi 中的物理卡号。双卡示例为 (2, 3)。
        gpu_ids=(2,),
        # 全局 batch size。双卡时 4 表示每卡 2 张图。
        train_batch_size=4,
        val_batch_size=4,
        # 每个 GPU 进程的数据加载 worker 数。
        workers=4,
        # None 使用 YAML 的输入尺寸，当前为 640。可填 768 等 32 的倍数。
        imgsz=None,
        # None 使用 YAML 的总轮数，当前为 72。仅试跑一轮可填 1。
        epochs=None,
        # 基础学习率和权重衰减。YAML 中单独定义的参数组使用各自的值。
        lr0=None,
        weight_decay=None,
        use_amp=True,
        seed=0,

        # 每次运行在此目录下保存独立的日志、配置和 checkpoint。
        output_root="output/runs",
        # 其他 YAML 参数也可在这里设置，例如 {"print_freq": 50}。
        overrides={},
    )
    raise SystemExit(trainer.run())

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        protected_namespaces=(),
    )

    # 数据库连接配置
    db_host: str = "192.168.33.253"
    db_port: int = 30100
    db_name: str = "algo"
    db_user: str = "root"
    db_password: str = "Hicc-pet-mysql-2026"

    @property
    def db_dsn(self) -> str:
        return (
            f"mysql+aiomysql://{self.db_user}:{self.db_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
            f"?charset=utf8mb4"
        )

    # 日志级别
    log_level: str = "info"

    # ── 行为识别端云模式与 TDengine 弃用开关 ─────────────────────────────
    # 行为识别已迁移至项圈端侧（GR5515 TinyML），端侧结果落入 pet_dog_behavior.d_{device_id}；
    # 服务端默认屏蔽原始 IMU 行为推理与已弃用的 TDengine 轮询，专职每日皮肤健康评估与基线更新。
    enable_server_behavior_inference: bool = False
    enable_tdengine_env_sync: bool = False
    device_sync_interval_sec: int = 600

    # ── 最新纯项圈皮肤评估模型配置（16/19维三模型软投票融合 + 三档佩戴门控 + 30天个体基线） ──
    skin_model_path: str = "weights/skin_ml/skin_v2_1215_ens.json"
    skin_pop_healthy_rate: float = 0.65          # 健康犬群体先验抓挠率（次/有效佩戴小时）
    skin_green_wear_minutes: int = 720           # 绿灯完整佩戴门槛（>=12h 正常评估并纳入基线）
    skin_yellow_wear_minutes: int = 240          # 黄灯半天佩戴门槛（4~12h 仅单向高置信预警，不污染基线；<4h 红灯跳过）
    skin_wear_bridge_gap_minutes: int = 90       # 端侧离散行为片段间最大佩戴桥接空档（分钟，中间无松动4/摘下5时计入佩戴）
    enable_petos_skin_table_write: bool = True   # 将皮肤评估结果同步写入业务库 hiccpet_petos.algo_skin_assessment
    enable_petos_c_score_write: bool = False     # 可选：待后端停用旧规则 scratch-burden-score 后直接写 protocol_c_score_record

    # 旧版服务端行为识别模型配置（仅在 enable_server_behavior_inference=True 时加载）
    model_path: str = "weights/stable_v2_rf/ml_rf.pkl"
    imu_sample_rate: int = 25
    window_seconds: float = 2.0
    window_overlap: float = 0.5
    confidence_threshold: float = 0.0

    imu_device_acc_unit:  str = "ms2"
    imu_device_gyro_unit: str = "dps"
    imu_model_acc_unit:   str = "ms2"
    imu_model_gyro_unit:  str = "dps"

    smooth_window: int = 5
    postprocess: str = "v2"
    verbose_inference: bool = False

    # 调度器参数
    fetch_interval_sec: int = 15
    baseline_update_cron: str = "0 2 * * *"    # 每天 02:00 执行
    assessment_cron: str = "0 3 * * *"         # 每天 03:00 执行

    # 兼容旧版评分阈值参数
    phase1_threshold_z: float = 4.0
    phase1_threshold_consec: int = 5
    phase1_threshold_avgz: float = 5.0

    phase2_threshold_z: float = 3.5
    phase2_threshold_consec: int = 4
    phase2_threshold_avgz: float = 4.0

    phase3_threshold_z: float = 2.5
    phase3_threshold_consec: int = 3
    phase3_threshold_avgz: float = 3.5

    baseline_std_floor: float = 2.0
    baseline_std_floor_wpeb: float = 1.0

    cst_timezone: str = "America/New_York"

    night_hour_start: int = 22   # 22:00
    night_hour_end: int = 6      # 06:00
    min_wear_minutes: int = 480  # 兼容旧参数

    # MySQL 库名称
    pg_schema_behavior: str = "pet_dog_behavior"
    pg_schema_assessment: str = "pet_dog_skin_assessment"
    pg_schema_environment: str = "pet_dog_environment"
    pg_schema_baseline: str = "pet_dog_scratch_baseline"
    pg_schema_daily_summary: str = "pet_dog_daily_summary"

    # 业务数据库（设备绑定、宠物档案及 algo_skin_assessment 汇总结果表）
    biz_schema: str = "hiccpet_petos"

    # 已弃用的 TDengine 配置（仅历史回溯或手动开启旧版推理时备用）
    td_host: str = "192.168.33.253"
    td_port: int = 6041
    td_user: str = "root"
    td_password: str = "taosdata"
    td_database: str = "hiccpet_device"
    td_supertable: str = "imu_data"
    td_supertable_env: str = "env_data"
    td_supertable_neck_temp: str = "body_temp_data"
    td_supertable_battery: str = "battery_data"
    td_batch_size: int = 50000

    device_concurrency: int = 100
    db_pool_size: int = 50
    db_max_overflow: int = 100


settings = Settings()

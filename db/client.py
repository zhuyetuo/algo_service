from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase

from config import settings

engine = create_async_engine(
    settings.db_dsn,
    pool_size=settings.db_pool_size,
    max_overflow=settings.db_max_overflow,
)
AsyncSessionLocal = async_sessionmaker(engine, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


PETOS_SKIN_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS `{biz}`.`algo_skin_assessment` (
    `id`                    BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
    `device_id`             BIGINT UNSIGNED NOT NULL COMMENT '设备ID (device.id)',
    `pet_id`                BIGINT UNSIGNED NOT NULL DEFAULT 0 COMMENT '宠物ID (pet.id)',
    `bind_id`               BIGINT UNSIGNED DEFAULT NULL COMMENT '绑定记录ID',
    `stat_date`             DATE            NOT NULL COMMENT '统计日期（用户本地时区）',
    `stat_date_ts`          BIGINT          NOT NULL COMMENT '当地零点UTC毫秒时间戳',
    `user_timezone`         VARCHAR(64)     NOT NULL DEFAULT 'UTC' COMMENT '用户IANA时区',
    `skin_tier`             VARCHAR(8)      NOT NULL DEFAULT 'S0' COMMENT '皮肤健康等级：S0=正常, S1=轻度留意, S2=建议看兽医',
    `tier_idx`              TINYINT         NOT NULL DEFAULT 0 COMMENT '等级枚举：0=S0, 1=S1, 2=S2',
    `p_s0`                  DECIMAL(6,4)    NOT NULL DEFAULT 1.0000 COMMENT 'S0预测概率',
    `p_s1`                  DECIMAL(6,4)    NOT NULL DEFAULT 0.0000 COMMENT 'S1预测概率',
    `p_s2`                  DECIMAL(6,4)    NOT NULL DEFAULT 0.0000 COMMENT 'S2预测概率',
    `behavior_c_score`      DECIMAL(5,1)    NOT NULL DEFAULT 0.0 COMMENT '纯行为风险综合分(0-100)',
    `c_level`               VARCHAR(4)      NOT NULL DEFAULT 'C0' COMMENT '对应C等级：C0/C1/C2',
    `alert_level`           TINYINT         NOT NULL DEFAULT 0 COMMENT '告警等级：0=正常, 1=留意(S1), 2=建议就医(S2), 3=连续高风险',
    `is_abnormal`           TINYINT(1)      NOT NULL DEFAULT 0 COMMENT '是否异常(S1/S2)',
    `alert_reason`          VARCHAR(512)    DEFAULT NULL COMMENT '可解释评估结论与触发依据',
    `quality_tier`          VARCHAR(12)     NOT NULL DEFAULT 'red' COMMENT '佩戴质量档位：green(>=12h)/yellow(4-12h)/red(<4h)',
    `data_quality`          TINYINT         NOT NULL DEFAULT 1 COMMENT '0=绿灯有效天, 2=黄灯半天佩戴, 1=红灯佩戴不足',
    `wear_minutes`          INT UNSIGNED    NOT NULL DEFAULT 0 COMMENT '有效佩戴时长(分钟)',
    `scratch_count`         INT UNSIGNED    NOT NULL DEFAULT 0 COMMENT '当日抓挠次数',
    `scratch_duration_sec`  DECIMAL(10,2)   NOT NULL DEFAULT 0.00 COMMENT '当日抓挠总时长(秒)',
    `scratch_max_dur_sec`   DECIMAL(10,2)   NOT NULL DEFAULT 0.00 COMMENT '单次最长抓挠时长(秒)',
    `scratch_per_h`         DECIMAL(10,4)   NOT NULL DEFAULT 0.0000 COMMENT '每有效佩戴小时抓挠次数',
    `ema3_rate_per_h`       DECIMAL(10,4)   NOT NULL DEFAULT 0.0000 COMMENT '3日指数平滑抓挠率(次/h)',
    `baseline_rate_per_h`   DECIMAL(10,4)   NOT NULL DEFAULT 0.6500 COMMENT '30天个体健康基线抓挠率(次/h)',
    `cluster_count`         INT UNSIGNED    NOT NULL DEFAULT 0 COMMENT '10分钟内连续簇发抓挠次数',
    `night_scratch_count`   INT UNSIGNED    NOT NULL DEFAULT 0 COMMENT '夜间(22:00-06:00)抓挠次数',
    `deep_night_count`      INT UNSIGNED    NOT NULL DEFAULT 0 COMMENT '凌晨深睡(00:00-05:00)抓挠次数',
    `rest_interrupt_count`  INT UNSIGNED    NOT NULL DEFAULT 0 COMMENT '打断睡眠/静息抓挠次数',
    `consec_abnormal`       INT UNSIGNED    NOT NULL DEFAULT 0 COMMENT '连续异常天数',
    `eval_phase`            TINYINT         NOT NULL DEFAULT 0 COMMENT '基线阶段：0=适应学习期(<3绿灯天), 1=初评, 2=进阶, 3=稳态',
    `valid_days_30d`        INT UNSIGNED    NOT NULL DEFAULT 0 COMMENT '近30天绿灯有效天数',
    `total_green_days`      INT UNSIGNED    NOT NULL DEFAULT 0 COMMENT '历史累计绿灯有效天数',
    `features_json`         JSON            DEFAULT NULL COMMENT '16/19维特征向量快照',
    `model_version`         VARCHAR(64)     NOT NULL DEFAULT '' COMMENT '评估模型版本号',
    `created_at`            DATETIME(3)     NOT NULL DEFAULT CURRENT_TIMESTAMP(3),
    `updated_at`            DATETIME(3)     NOT NULL DEFAULT CURRENT_TIMESTAMP(3) ON UPDATE CURRENT_TIMESTAMP(3),
    PRIMARY KEY (`id`),
    UNIQUE KEY `uk_algo_skin_device_date` (`device_id`, `stat_date`),
    KEY `idx_algo_skin_pet_date` (`pet_id`, `stat_date`),
    KEY `idx_algo_skin_tier_date` (`stat_date`, `skin_tier`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='纯项圈端侧行为驱动·每日皮肤健康评估结果表'
"""


async def init_db():
    bootstrap_dsn = (
        f"mysql+aiomysql://{settings.db_user}:{settings.db_password}"
        f"@{settings.db_host}:{settings.db_port}/?charset=utf8mb4"
    )
    bootstrap = create_async_engine(bootstrap_dsn)
    async with bootstrap.begin() as conn:
        await conn.execute(text(f"CREATE DATABASE IF NOT EXISTS `{settings.db_name}`"))
        for db_name in (
            settings.pg_schema_behavior,
            settings.pg_schema_assessment,
            settings.pg_schema_environment,
            settings.pg_schema_baseline,
            settings.pg_schema_daily_summary,
        ):
            await conn.execute(text(f"CREATE DATABASE IF NOT EXISTS `{db_name}`"))
    await bootstrap.dispose()

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

        await conn.execute(text("""
            CREATE TABLE IF NOT EXISTS device_sync_state (
                device_id           BIGINT       PRIMARY KEY,
                user_id             BIGINT,
                pet_id              BIGINT,
                user_timezone       VARCHAR(64)  NOT NULL DEFAULT 'UTC',
                device_sn           VARCHAR(64),
                bind_id             BIGINT,
                last_processed_ts   BIGINT       NOT NULL DEFAULT 0,
                last_env_ts         BIGINT       NOT NULL DEFAULT 0,
                last_neck_temp_ts   BIGINT       NOT NULL DEFAULT 0,
                last_sync_at        BIGINT,
                updated_at          BIGINT
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """))

        col_row = (await conn.execute(text("""
            SELECT COUNT(*) FROM information_schema.COLUMNS
            WHERE TABLE_SCHEMA = :db AND TABLE_NAME = 'device_sync_state' AND COLUMN_NAME = 'pet_id'
        """), {"db": settings.db_name})).scalar()
        if not col_row:
            await conn.execute(text("ALTER TABLE device_sync_state ADD COLUMN pet_id BIGINT DEFAULT NULL AFTER user_id"))

        await conn.execute(text("""
            CREATE TABLE IF NOT EXISTS processing_errors (
                id          BIGINT       NOT NULL AUTO_INCREMENT PRIMARY KEY,
                device_id   BIGINT       NOT NULL,
                day_ts      BIGINT       NOT NULL,
                error_msg   TEXT         NOT NULL,
                retry_count INT          NOT NULL DEFAULT 0,
                status      VARCHAR(16)  NOT NULL DEFAULT 'pending',
                created_at  BIGINT       NOT NULL,
                updated_at  BIGINT       NOT NULL,
                UNIQUE KEY uq_device_day (device_id, day_ts)
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """))

        await conn.execute(text(f"""
            CREATE TABLE IF NOT EXISTS `{settings.pg_schema_baseline}`.pet_skin_baseline (
                device_id        BIGINT        PRIMARY KEY,
                baseline_mean    DECIMAL(6,2)  NOT NULL DEFAULT 0,
                baseline_std     DECIMAL(6,2)  NOT NULL DEFAULT 0,
                temp_coef        DECIMAL(5,3)  NOT NULL DEFAULT 0,
                valid_days       INT           NOT NULL DEFAULT 0,
                eval_phase       SMALLINT      NOT NULL DEFAULT 0,
                confidence       DECIMAL(4,2)  NOT NULL DEFAULT 0,
                wpeb_mean        DECIMAL(10,4),
                wpeb_std         DECIMAL(10,4),
                last_updated_ts  BIGINT,
                created_at       BIGINT        NOT NULL
            ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
        """))

        if settings.enable_petos_skin_table_write:
            biz_exists = (await conn.execute(text("""
                SELECT COUNT(*) FROM information_schema.SCHEMATA WHERE SCHEMA_NAME = :biz
            """), {"biz": settings.biz_schema})).scalar()
            if biz_exists:
                await conn.execute(text(PETOS_SKIN_TABLE_DDL.format(biz=settings.biz_schema)))


async def close_db():
    await engine.dispose()


async def get_session() -> AsyncSession:
    async with AsyncSessionLocal() as session:
        yield session

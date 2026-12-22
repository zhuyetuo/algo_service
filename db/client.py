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


PETOS_CSCORE_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS `{biz}`.`algo_skin_assessment` (
    `id`                    BIGINT UNSIGNED NOT NULL AUTO_INCREMENT COMMENT '主键',
    `device_id`             BIGINT UNSIGNED NOT NULL COMMENT '设备ID (device.id)',
    `pet_id`                BIGINT UNSIGNED NOT NULL DEFAULT 0 COMMENT '宠物ID (pet.id)',
    `bind_id`               BIGINT UNSIGNED DEFAULT NULL COMMENT '绑定记录ID',
    `stat_date`             DATE            NOT NULL COMMENT '统计日期（用户本地时区）',
    `stat_date_ts`          BIGINT          NOT NULL COMMENT '当地零点UTC毫秒时间戳',
    `user_timezone`         VARCHAR(64)     NOT NULL DEFAULT 'UTC' COMMENT '用户IANA时区',
    `c_level`               VARCHAR(4)      NOT NULL DEFAULT 'C0' COMMENT '硬件行为C等级：C0=正常, C1=轻度异常, C2=明显异常（供后端结合其他信号判定S）',
    `c_idx`                 TINYINT         NOT NULL DEFAULT 0 COMMENT 'C等级枚举：0=C0, 1=C1, 2=C2',
    `c_value`               DECIMAL(8,2)    NOT NULL DEFAULT 0.00 COMMENT '硬件行为C评分(0-100)',
    `is_red_flag`           TINYINT(1)      NOT NULL DEFAULT 0 COMMENT '是否触发红旗强异常信号',
    `p_c0`                  DECIMAL(6,4)    NOT NULL DEFAULT 1.0000 COMMENT 'C0预测概率',
    `p_c1`                  DECIMAL(6,4)    NOT NULL DEFAULT 0.0000 COMMENT 'C1预测概率',
    `p_c2`                  DECIMAL(6,4)    NOT NULL DEFAULT 0.0000 COMMENT 'C2预测概率',
    `alert_level`           TINYINT         NOT NULL DEFAULT 0 COMMENT '行为异常强度：0=C0正常, 1=C1轻度异常, 2=C2明显异常, 3=C2连续高风险',
    `is_abnormal`           TINYINT(1)      NOT NULL DEFAULT 0 COMMENT '行为是否异常(C1/C2)',
    `alert_reason`          VARCHAR(512)    DEFAULT NULL COMMENT '可解释C评分结论与触发依据',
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
    KEY `idx_algo_skin_clevel_date` (`stat_date`, `c_level`)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_general_ci COMMENT='纯项圈端侧行为驱动·每日硬件行为C评分评估表（输出C0/C1/C2，供后端结合判定S）'
"""


async def ensure_petos_cscore_table(conn_or_session) -> None:
    biz = settings.biz_schema
    await conn_or_session.execute(text(PETOS_CSCORE_TABLE_DDL.format(biz=biz)))
    cols_rows = (await conn_or_session.execute(text("""
        SELECT COLUMN_NAME FROM information_schema.COLUMNS
        WHERE TABLE_SCHEMA = :biz AND TABLE_NAME = 'algo_skin_assessment'
    """), {"biz": biz})).fetchall()
    cols = {r[0] for r in cols_rows}
    # 若存在旧版 S 命名列则自动在线迁移为纯 C 命名列
    if "skin_tier" in cols:
        if "c_idx" not in cols:
            await conn_or_session.execute(text(f"ALTER TABLE `{biz}`.`algo_skin_assessment` CHANGE COLUMN `tier_idx` `c_idx` TINYINT NOT NULL DEFAULT 0 COMMENT 'C等级枚举：0=C0, 1=C1, 2=C2'"))
        if "c_value" not in cols and "behavior_c_score" in cols:
            await conn_or_session.execute(text(f"ALTER TABLE `{biz}`.`algo_skin_assessment` CHANGE COLUMN `behavior_c_score` `c_value` DECIMAL(8,2) NOT NULL DEFAULT 0.00 COMMENT '硬件行为C评分(0-100)'"))
        if "is_red_flag" not in cols:
            await conn_or_session.execute(text(f"ALTER TABLE `{biz}`.`algo_skin_assessment` ADD COLUMN `is_red_flag` TINYINT(1) NOT NULL DEFAULT 0 COMMENT '是否触发红旗强异常信号' AFTER `c_value`"))
        if "p_c0" not in cols and "p_s0" in cols:
            await conn_or_session.execute(text(f"ALTER TABLE `{biz}`.`algo_skin_assessment` CHANGE COLUMN `p_s0` `p_c0` DECIMAL(6,4) NOT NULL DEFAULT 1.0000 COMMENT 'C0预测概率'"))
        if "p_c1" not in cols and "p_s1" in cols:
            await conn_or_session.execute(text(f"ALTER TABLE `{biz}`.`algo_skin_assessment` CHANGE COLUMN `p_s1` `p_c1` DECIMAL(6,4) NOT NULL DEFAULT 0.0000 COMMENT 'C1预测概率'"))
        if "p_c2" not in cols and "p_s2" in cols:
            await conn_or_session.execute(text(f"ALTER TABLE `{biz}`.`algo_skin_assessment` CHANGE COLUMN `p_s2` `p_c2` DECIMAL(6,4) NOT NULL DEFAULT 0.0000 COMMENT 'C2预测概率'"))
        await conn_or_session.execute(text(f"ALTER TABLE `{biz}`.`algo_skin_assessment` DROP COLUMN `skin_tier`"))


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
                await ensure_petos_cscore_table(conn)


async def close_db():
    await engine.dispose()


async def get_session() -> AsyncSession:
    async with AsyncSessionLocal() as session:
        yield session

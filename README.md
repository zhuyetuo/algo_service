# algo_service

智能宠物项圈皮肤健康评估服务（**端侧行为识别 + 云端个体化机器学习皮肤评估**）。

- **行为识别（已迁移至项圈端侧）**：GR5515 端侧直接完成运动、睡眠、抓挠、松动/未佩戴识别并上报事件至 `pet_dog_behavior.d_{device_id}`；服务端原始 IMU 行为推理与已弃用的 **TDengine** 默认全部屏蔽（零轮询、零依赖）。
- **皮肤健康评估（最新 16/19 维三模型软投票融合）**：基于端侧行为事件提取 16 维昼夜节律/簇发/睡眠打断/长抓挠/个体相对偏离特征（支持可选 3 维活力特征扩展至 19 维），通过 `XGBoost + GBDT + RandomForest` 软投票融合（纯 NumPy JSON 树推理，无 `pickle`/`xgboost` 版本脆弱性）输出 `S0 / S1 / S2` 等级、概率分布与 `0~100` 风险分。
- **抗断联三档佩戴门控 & 30 天因果绿灯个体基线**：
  - **绿灯（`>= 12h`）**：正常输出 `S0 / S1 / S2`，并纳入 30 天个体健康基线；
  - **黄灯（`4 ~ 12h`）**：半天佩戴单向高置信预警（仅高把握 `S1/S2` 告警，`S0` 仅观察且**绝不污染基线**）；
  - **红灯（`< 4h`）**：佩戴不足跳过评估、不误报、原样保持连续异常天数；
  - **新戴适应期保护**：满 5 个绿灯天自动剥离前 1~2 天新戴项圈不适应高抓挠尖峰，1~6 天向群体健康先验（`0.65 次/h`）做经验贝叶斯收缩。

---

## 快速启动

**前置条件**：仅需连接远端 MySQL（默认 `192.168.33.253:30100`，**无需 TDengine**）。

```bash
# 1. 配置环境变量
cp .env.example .env

# 2. 构建并启动容器
docker compose up -d --build

# 3. 健康检查
curl -s http://localhost:8000/health | python3 -m json.tool
```

期望返回：

```json
{
  "status": "ok",
  "mysql": "ok",
  "tdengine": "disabled",
  "behavior_inference": "disabled (edge_on_device)",
  "skin_model": {
    "available": true,
    "version": "skin_suite_v2_20261215",
    "variants": ["16feat", "19feat"],
    "path": "/app/weights/skin_ml/skin_v2_1215_ens.json"
  }
}
```

---

## 数据库读写契约（MySQL `192.168.33.253:30100`）

| 库 / 表 | 读写方向 | 说明 |
|---------|----------|------|
| `pet_dog_behavior.d_{device_id}` | **只读（输入）** | 端侧上报的行为片段：`behavior`（`1`=活动, `2`=睡觉, `3`=抓挠, `4`=松动, `5`=未佩戴）、`ts_start`、`ts_end`、`confidence`、`user_timezone`。评估器自动对嵌套在活动/睡眠段内的抓挠做区间求并去重，并对 `<= 90min` 静息空档做佩戴桥接 |
| `hiccpet_petos.device_bind_history` / `device` / `user` / `learning_period` | **只读（输入）** | 解析活跃绑定的 `device_id`、`pet_id`、`bind_id` 与用户时区 |
| `hiccpet_petos.algo_skin_assessment` | **写入（主业务输出）** | 业务主库统一皮肤评估结果表，唯一键 `(device_id, stat_date)`，二级索引 `(pet_id, stat_date)`，含 `skin_tier (S0/S1/S2)`、`p_s0/p_s1/p_s2`、`behavior_c_score (0~100)`、`c_level (C0/C1/C2)`、`quality_tier (green/yellow/red)`、`wear_minutes`、`scratch_per_h`、`baseline_rate_per_h`、`alert_reason`、`features_json` 等 |
| `pet_dog_skin_assessment.d_{device_id}` | **写入（分设备兼容表）** | 保留原有列结构并新增 `skin_tier`、`p_s0/p_s1/p_s2`、`quality_tier`、`scratch_per_h`、`baseline_rate_per_h`、`model_version` |
| `pet_dog_daily_summary.d_{device_id}` | **写入（分设备日汇总）** | 去重后的每日 `sleep_min`、`move_min`、`scratch_min`、`wear_min`、`off_min` 与状态灯 |
| `pet_dog_scratch_baseline.pet_skin_baseline` | **写入（个体基线表）** | 30 天绿灯个体抓挠率基线（`wpeb_mean` 为 `次/有效佩戴小时`，`baseline_mean` 为折算日抓挠次数） |

> 注：`hiccpet_petos` 中另有可选开关 `ENABLE_PETOS_C_SCORE_WRITE=false`（默认关闭，避免与后端现有定时任务冲突；后续后端切换协议状态机数据源时可直接读 `hiccpet_petos.algo_skin_assessment` 或开启该开关）。

---

## HTTP 接口

### 1. 查询设备最新（或指定日期）皮肤评估报告

```bash
curl -s "http://localhost:8000/api/v1/assessment/report/99900000370010?stat_date=2026-12-20" | python3 -m json.tool
```

### 2. 按需立即触发单设备皮肤评估并落库

```bash
curl -s -X POST "http://localhost:8000/api/v1/assessment/trigger/991122" \
  -H "Content-Type: application/json" \
  -d '{"stat_date": "2026-12-14"}' | python3 -m json.tool
```

### 3. 无状态行为片段即时评估（联调 / 测试专用，不写库）

```bash
curl -s -X POST "http://localhost:8000/api/v1/assessment/evaluate-events" \
  -H "Content-Type: application/json" \
  -d '{
    "stat_date_ts": 1797724800000,
    "user_timezone": "UTC",
    "events": [
      {"ts_start": 1797724800000, "ts_end": 1797753600000, "behavior": 2, "confidence": 0.95},
      {"ts_start": 1797753600000, "ts_end": 1797782400000, "behavior": 1, "confidence": 0.90},
      {"ts_start": 1797760800000, "ts_end": 1797760815000, "behavior": 3, "confidence": 0.92}
    ],
    "history": []
  }' | python3 -m json.tool
```

### 4. 服务端行为推理屏蔽状态查询

- `GET /api/v1/inference/status`：返回 `server_behavior_inference_enabled: false`（`mode: "edge_on_device"`）。
- `POST /api/v1/inference/predict`：默认返回 `HTTP 503`（提示已切换至端侧推理，不加载旧版 `ml_rf.pkl`）。

---

## 核心环境变量

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| `DB_HOST` / `DB_PORT` | `192.168.33.253` / `30100` | MySQL 地址与端口 |
| `DB_USER` / `DB_PASSWORD` | `root` / `***` | MySQL 账号密码 |
| `BIZ_SCHEMA` | `hiccpet_petos` | 业务主库（绑定信息来源 + `algo_skin_assessment` 写入目标库） |
| `PG_SCHEMA_BEHAVIOR` | `pet_dog_behavior` | 端侧行为识别结果分表库 |
| `ENABLE_SERVER_BEHAVIOR_INFERENCE` | `false` | 默认屏蔽服务端 IMU 行为推理 |
| `ENABLE_TDENGINE_ENV_SYNC` | `false` | 默认关闭已弃用的 TDengine 环境同步 |
| `SKIN_MODEL_PATH` | `weights/skin_ml/skin_v2_1215_ens.json` | 16/19 维三模型融合权重文件 |
| `SKIN_GREEN_WEAR_MINUTES` | `720` | 绿灯完整佩戴门槛（12 小时） |
| `SKIN_YELLOW_WEAR_MINUTES` | `240` | 黄灯半天佩戴门槛（4 小时，`<4h` 红灯跳过） |
| `SKIN_WEAR_BRIDGE_GAP_MINUTES` | `90` | 端侧离散佩戴片段间最大静息桥接空档（分钟） |
| `ENABLE_PETOS_SKIN_TABLE_WRITE` | `true` | 是否同步写入 `hiccpet_petos.algo_skin_assessment` |
| `ASSESSMENT_CRON` | `0 3 * * *` | 每日批量皮肤评估定时表达式 |
| `BASELINE_UPDATE_CRON` | `0 2 * * *` | 每日 30 天个体基线刷新定时表达式 |

---

## 单元测试

```bash
docker exec algo_service python -m pytest tests/unit/ -q
```

共 **226** 项单元测试通过，覆盖：端侧嵌套抓挠重叠去重与空档桥接、16/19 维 `XGB+GBDT+RF` 推理一致性、红/黄/绿三档佩戴门控、新戴项圈适应期尖峰剥离、经验贝叶斯基线收缩、服务端行为推理屏蔽与无 TDengine 健康检查。

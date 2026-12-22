# algo_service

智能宠物项圈硬件行为 **C 评分**评估服务（**端侧行为识别 + 云端个体化机器学习 C 等级评估**）。

- **职责边界（仅输出 C，不输出 S）**：
  - 本算法服务基于项圈端侧上报的行为事件，专职评估每日硬件行为等级 **`C0 / C1 / C2`**、行为风险分 **`c_value`（`0~100`）**、各类概率 **`p_c0 / p_c1 / p_c2`**、红旗标记 **`is_red_flag`**，并同时附带**两层解释说明**：
    1. **`reason_brief`（简单说明）**：一句话直观概括为什么是当前 `C` 结果（覆盖 `C0 / C1 / C2`、基线学习期及佩戴门控全部场景）；
    2. **`reason_detail`（详细解释说明）**：按【评估结论】【佩戴与基线】【频次与时长】【簇发与睡眠影响】【判定依据】五段输出完整定量证据；
  - 综合皮肤协议等级（`S` 等级）由后端结合本服务输出的 `C` 等级及其他业务信号（问卷、复查等）统一判定，算法侧不涉足 `S`。
- **行为识别（已迁移至项圈端侧）**：GR5515 端侧直接完成运动、睡眠、抓挠、松动/未佩戴识别并上报事件至 `pet_dog_behavior.d_{device_id}`；服务端原始 IMU 行为推理与已弃用的 **TDengine** 默认全部屏蔽（零轮询、零依赖）。
- **硬件行为 C 评分模型（16/19 维三模型软投票融合 + 三档佩戴门控 + 30 天个体基线）**：
  - 基于端侧行为事件提取 16 维昼夜节律/簇发/睡眠打断/长抓挠/个体相对偏离特征（支持可选 3 维活力特征扩展至 19 维），通过 `XGBoost + GBDT + RandomForest` 软投票融合输出 **`C0 / C1 / C2`**。
  - **绿灯（`>= 12h`）**：正常输出 `C0 / C1 / C2`，并纳入 30 天个体健康基线；
  - **黄灯（`4 ~ 12h`）**：半天佩戴单向高置信预警（仅高把握 `C1/C2` 预警，`C0` 仅观察且**绝不污染基线**）；
  - **红灯（`< 4h`）**：佩戴不足跳过评估、不误报、原样保持连续异常天数。

---

## 快速启动

**前置条件**：仅需连接远端 MySQL（默认 `192.168.33.253:30100`，**无需 TDengine**）。

```bash
cp .env.example .env
docker compose up -d --build
curl -s http://localhost:8000/health | python3 -m json.tool
```

---

## 数据库读写契约（MySQL `192.168.33.253:30100`）

| 库 / 表 | 读写方向 | 说明 |
|---------|----------|------|
| `pet_dog_behavior.d_{device_id}` | **只读（输入）** | 端侧上报的行为片段：`behavior`（`1`=活动, `2`=睡觉, `3`=抓挠, `4`=松动, `5`=未佩戴）、`ts_start`、`ts_end`、`confidence`、`user_timezone`。自动对嵌套在活动/睡眠段内的抓挠做区间求并去重，并对 `<= 90min` 静息空档做佩戴桥接 |
| `hiccpet_petos.device_bind_history` / `device` / `user` / `learning_period` | **只读（输入）** | 解析活跃绑定的 `device_id`、`pet_id`、`bind_id` 与用户时区 |
| `hiccpet_petos.algo_skin_assessment` | **写入（主业务输出）** | 业务主库统一硬件行为 C 评分结果表，唯一键 `(device_id, stat_date)`，索引 `(pet_id, stat_date)`，输出 **`c_level (C0/C1/C2)`**、`c_idx (0/1/2)`、**`c_value (0~100)`**、**`is_red_flag`**、**`p_c0 / p_c1 / p_c2`**、**`reason_brief`（简单说明）**、**`reason_detail`（详细解释说明）**、`quality_tier (green/yellow/red)`、`wear_minutes`、`scratch_per_h`、`baseline_rate_per_h`、`features_json` 等 |
| `hiccpet_petos.protocol_c_score_record` | **可选直写（开关控制）** | 通过 `ENABLE_PETOS_C_SCORE_WRITE=true` 可直接写入 `protocol_c_score_record`（`c_level`、`c_value`、`is_red_flag`），供后端 `protocol-ctos` 状态机结合其他信号判定 `S` |
| `pet_dog_skin_assessment.d_{device_id}` | **写入（分设备评估表）** | 包含 `c_level`、`c_value`、`is_red_flag`、`p_c0/p_c1/p_c2`、`quality_tier`、`scratch_per_h`、`baseline_rate_per_h` |
| `pet_dog_daily_summary.d_{device_id}` | **写入（分设备日汇总）** | 去重后的每日 `sleep_min`、`move_min`、`scratch_min`、`wear_min`、`off_min` 与状态灯 |
| `pet_dog_scratch_baseline.pet_skin_baseline` | **写入（个体基线表）** | 30 天绿灯个体抓挠率基线 |

---

## HTTP 接口

- `GET /api/v1/assessment/report/{device_id}?stat_date=YYYY-MM-DD`：查询设备硬件行为 C 评分报告（返回 `c_level`、`c_idx`、`c_value`、`is_red_flag`、`probabilities: [p_c0, p_c1, p_c2]` 等）。
- `POST /api/v1/assessment/trigger/{device_id}`：按需立即拉取指定设备端侧行为并计算 C 评分落库。
- `POST /api/v1/assessment/evaluate-events`：无状态传入行为事件数组，即时返回 `C0 / C1 / C2` 评估详情。
- `GET /api/v1/inference/status` / `POST /api/v1/inference/predict`：服务端原始 IMU 行为推理默认屏蔽（返回 `503`）。

---

## 单元测试

```bash
docker exec algo_service python -m pytest tests/unit/ -q
```

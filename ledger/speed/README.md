# speed/ — CPU 속도·비용 원장

## 2026-09-15 — 라우터 임베더의 CPU 비용 (배치 × 스레드 × pinning × 런타임)

질문: `SKILLRET-Edge-22M-int4` 를 라우터 서버에서 수없이 호출할 때 CPU 를 얼마나 먹고 어떻게 최소화하나.
주지표는 **질의 1건당 CPU 시간(ms)** (서버 비용), 보조지표는 벽시계 지연과 동시 점유 코어수.
스크립트 `scripts/cpu_pinning_bench.py`, 그림 `scripts/plot_cpu_cost.py` → `figures/cpu-cost-*.pdf|png`.
질의 512건(SkillRet test, 평균 272 토큰 → max_seq 128 로 절단), 셀당 3회 중앙값, spread 병기.

⛔ 전제: sentence-transformers 경로는 `model.safetensors`(int4 값을 fp16 으로 되돌린 것)를 **fp32 로 계산**한다.
int4 는 저장(17 MB)을 줄이지 CPU 를 줄이지 않는다. CPU 를 줄이는 손잡이는 스레드 수·배치·정수 커널(ONNX int8)이다.

| 파일 | 기계 | 경로 | 비고 |
|---|---|---|---|
| `2026-09-15-cpu-cost-m4pro-torch.json` | Apple M4 Pro (8P+4E) | torch fp32, 스레드 1/2/4/8 × 배치 1~64 | pinning 불가(macOS) |
| `2026-09-15-cpu-cost-m4pro-onnx-int8.json` | M4 Pro | onnxruntime dynamic-int8, 스레드 1/2/4 | T=1 B=1·2 는 `contaminated` (잡 제출과 겹침) |
| `2026-09-15-cpu-cost-m4pro-onnx-int8-smallbatch.json` | M4 Pro | ORT int8, 1 스레드, 배치 1~8 재측정 | 위 두 셀의 정본 |
| `2026-09-15-cpu-cost-m4pro-onnx-int8-nospin.json` | M4 Pro | ORT int8, 2/4 스레드, `allow_spinning=0` | 스핀 대기 제거 효과 |
| `xeon8592v/` | **Intel Xeon Platinum 8592V** (B200 노드 `bm-b200-jz00wp9d`, CPU 전용 파드 8 vCPU cgroup, 256스레드 호스트 공유) | torch 스레드 1/2/4/8 · pinning 1/2/4코어 · OMP_WAIT_POLICY ACTIVE/PASSIVE · ORT int8 1/2/4 · ORT int8 pin · ORT fp32 | 잡 `srcpupin` (`job/cpupin_spec.json`). ⛔ 잡 이름은 EPYC 을 가정했으나 실제 노드는 Xeon — `cpu` 필드가 정본, 파일명은 xeon 으로 고침 |

### M4 Pro 에서 읽히는 것 (절대값은 서버로 일반화 금지)
- torch fp32 는 **1 스레드가 CPU-초 최저**(단건 15.6 ms/q)이고 스레드를 8 로 늘리면 27.8 ms/q — CPU 1.8배에 단건 지연은 더 나쁘다(19.5→31.5 ms). 22M 은 스레드 동기화 비용이 연산을 이긴다.
- ORT dynamic-int8 1 스레드는 배치와 무관하게 **8.2~9.4 ms/q, 정확히 1코어**, 단건 지연 8.6 ms — torch 1 스레드 대비 CPU 약 1.7배 절감, 지연 2.3배 개선.
- ORT 다중 스레드는 기본 스핀 대기로 cores≈T(2 스레드 = 2코어, 4 = 4코어)를 태우고 유휴 1초당 13~37 ms 를 소모한다. `session.intra_op.allow_spinning=0` 이면 2 스레드가 10.9 ms/q·1.6~1.8코어·지연 6~7 ms 로 살아난다 — 지연 1.5 ms 를 CPU +25% 로 사는 거래.
- 배치는 torch 에서는 지연을 크게 줄이고(8 스레드 64 배치 8.2 ms/q) CPU 는 완만히 줄인다. ORT 1 스레드에서는 CPU 가 배치에 거의 무관하다.

### 처방 (M4 기준 잠정, EPYC 값으로 확정)
라우터 서버는 **ORT dynamic-int8 · 1 스레드 · 프로세스당 1코어 고정 · 필요 QPS 만큼 프로세스 복제**가 CPU-초 최저다.
지연을 더 깎아야 하면 2 스레드 + no-spin. torch 경로를 써야 하면 `OMP_NUM_THREADS=1` 이 유일한 옵션이다.

### Xeon 8592V 파드에서 읽히는 것 (배포 타깃 ISA, 8 vCPU 파드, B=1 / B=16 셀)
| 구성 | CPU ms/질의 (B=1) | 지연 ms (B=1) | 점유 코어 | 유휴 소모 ms/s |
|---|---|---|---|---|
| torch fp32 · 1 thr | 26.9 | 26.9 | 1.00 | 0 |
| torch fp32 · 2 thr | 31.7 | 15.9 | 2.00 | 10 |
| torch fp32 · 4 thr (기본 OMP) | 47.8 | 12.0 | 4.00 | 10 |
| torch fp32 · 8 thr (**torch 기본값**) | **74.8** | 9.4 | 8.00 | 20 |
| torch fp32 · 4 thr · `OMP_WAIT_POLICY=PASSIVE` | 35.9 | 13.2 | 2.73 | 0 |
| torch fp32 · 4 thr · `OMP_WAIT_POLICY=ACTIVE` | 43.0 | 10.8 | 4.00 | **3000** |
| torch fp32 · 1 thr · pin core 0 | 27.4 | 27.4 | 1.00 | 0 |
| torch fp32 · 4 thr · pin cores 0-3 | 43.4 | 10.9 | 4.00 | 20 |
| ORT dynamic-int8 · 1 thr | **14.5** | 14.5 | 1.00 | 0 |
| ORT dynamic-int8 · 1 thr · pin core 0 | 14.8 | 14.8 | 1.00 | 0 |
| ORT dynamic-int8 · 2 thr (스핀 기본) | 21.5 | 10.7 | 2.00 | **590** |
| ORT dynamic-int8 · 4 thr (스핀 기본) | 40.4 | 10.1 | 4.00 | **1770** |
| ORT fp32 · 1 thr | 29.0 | 28.9 | 1.00 | 0 |

- **"CPU 몇 개 쓰나"**: 손대지 않은 torch 기본값은 8 스레드 = 파드의 vCPU 전부를 요청마다 점유하고, 질의당 CPU 는 1 스레드의 **2.8배**(74.8 vs 26.9 ms)다. 지연 이득은 26.9→9.4 ms.
- **pinning 은 CPU 를 줄이지 않는다**: 같은 스레드 수에서 고정/비고정의 CPU-ms 차이는 ±2% (27.4 vs 26.9, 43.4 vs 47.8). 이 파드는 cpuset 없이 quota 만 걸린 공유 호스트라 스케줄러 이동 비용이 이미 작았다. pinning 의 값은 지연 분산(다른 테넌트와의 코어 경합)을 줄이는 데 있지 CPU-초 절감이 아니다.
- **스핀 대기가 진짜 비용**: ORT 다중 스레드는 요청 사이에도 스레드당 1코어를 태운다(4 스레드 = 유휴 1초당 1.77코어·초). torch ACTIVE 도 3코어·초. 서버에서는 `allow_spinning=0`(ORT) / `OMP_WAIT_POLICY=PASSIVE`(torch) 가 필수이고, PASSIVE 는 요청 처리 CPU 도 25% 줄인다(47.8→35.9).
- **ORT int8 1 스레드가 CPU-초 최저**: 14.5 ms/질의 = 코어당 약 69 QPS. torch 1 스레드 대비 1.86배, torch 기본값 대비 **5.2배** 싸다. 배치는 1 스레드 ORT 에서 CPU 를 거의 안 바꾼다(14.5~15.6).

### 처방 (확정)
1. 런타임: ONNX Runtime dynamic-int8 (`scripts/export_onnx.py --quantize int8`, 코사인 1.0000). fp32 ONNX 는 torch 와 같다 — int8 커널이 이득의 전부다.
2. 스레드: 프로세스당 `intra_op_num_threads=1`, `inter_op=1`. 다중 스레드를 써야 하면 반드시 `session.intra_op.allow_spinning=0`.
3. 스케일: 필요 QPS ÷ 69 만큼 프로세스(또는 uvicorn 워커)를 띄우고, 워커별 `taskset`/cpuset 고정은 **지연 안정용**으로만.
4. torch 를 유지해야 하면 `OMP_NUM_THREADS=1` (또는 `OMP_WAIT_POLICY=PASSIVE` + 2~4 스레드).
5. 라우터 질의는 `max_seq_length=128` 절단이 이미 적용된 수치다 — 더 긴 컨텍스트를 넣으면 비용은 선형 이상으로 는다.

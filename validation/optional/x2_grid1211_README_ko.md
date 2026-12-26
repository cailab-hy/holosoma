# X2 α 격자: 세 PC에서 할 일 (2026-12-26 갱신)

X2 오프라인 RL 격자 405런을 세 PC에 나눠 돌린다. 모든 명령은 repo 루트(`holosoma/`)에서 실행한다. 스크립트는 `validation/optional/x2_grid_pcs.sh` 하나다.

## 1. 지금 기본 데이터

| 모션 | 기본 레퍼런스·데이터 | 바뀐 날 | 데이터 행 수 | 그 전 데이터 |
|---|---|---|---|---|
| kick2 | 킥 1을 1.15배 빠르게 하고 킥 2 착지를 고친 것 (teacher seed 1) | **2026-12-26** | 2,516,114 | k070s. 이름에 `k070s`를 붙여 남겨 둠 |
| largebox | lb_fwd_lw3 (teacher seed 1) | 2026-12-21 | 2,521,139 | rules1210 |
| dance1 | rules1210 | 2026-12-11 | 2,514,554 | |

- 파일 이름은 모두 기본 이름 그대로다. 내용만 바뀌었으므로, 예전 파일이 남아 있는 PC에서는 아래 3번의 `prepare`를 꼭 거친다.
- kick2의 teacher는 킥 2 착지가 기준(1.5 m/s · 12°)을 넘지만(1.8 m/s · 21°) 실험 데이터용으로만 예외로 둔다(2026-12-26 결정). 실물용 kick2 정책 묶음 `logs/teacher/kick2`는 k070s 그대로다.

## 2. 분담과 순서

(모션, 시드) 한 칸은 한 PC에서만 돈다. 같은 시드 안의 방법·α 비교가 모두 같은 장비에서 나오게 하기 위해서다.

| PC 이름 | GPU | 동시 런 | kick2 | largebox | dance1 | 작업 수 |
|---|---|---|---|---|---|---|
| `main` | RTX 6000 Ada 48 GB | 3 | 시드 1·2·3 | 시드 1·2·3 | 시드 1·2 | 222 (12/26 저녁까지 49개는 끝났거나 도는 중) |
| `r3090` | RTX 3090 24 GB | 2 | 시드 4 | 시드 4 | 시드 3·4 | 108 |
| `r7780` | RTX 5000 Ada Laptop 16 GB | 1 | 시드 5 | 시드 5 | 시드 5 | 75 |

- BC·IQL은 칸을 맡은 PC가 돌린다. 시드 5의 BC·IQL만 main이 맡는다.
- 세 PC 모두 같은 순서로 돈다.
  1. kick2와 largebox의 CQL·PRe-CQL (α 5, 3, 2, 1, 0.3)
  2. kick2와 largebox의 나머지 방법 (BC, IQL, Hong-AW, EPQ, ACL-QL v2)
  3. dance1 (이미 끝난 런은 건너뛴다)

예상 시간(시작한 뒤 며칠째에 끝나는지). main은 전에 잰 런 시간으로 계산했고, 나머지 두 PC는 GPU 비교로 잡은 추정이다. 디스크는 런이 새로 쓰는 양이다.

| PC | 1번 끝 | 2번 끝 | 3번 끝 | 필요한 디스크 |
|---|---|---|---|---|
| main | 1.4일 | 6.3일 | 7.5일 | 373 GB |
| r3090 | 1.4일 (1.1–1.7) | 4.6일 (3.8–5.8) | 9.2일 (7.7–11.5) | 236 GB |
| r7780 | 2.0일 (1.7–2.6) | 6.6일 (5.5–8.2) | 9.9일 (8.2–12.3) | 167 GB |

- dance1을 12/11 이후에 이미 돌렸다면 3번은 그만큼 짧아진다.
- 디스크가 20 GB보다 적게 남으면 워커는 새 런을 시작하지 않고 기다린다. 자리를 비우면 5분 안에 저절로 이어서 돈다. `status`의 `disk:` 줄에 `NOT ENOUGH`가 나오면 끝까지 돌리기에는 모자란다는 뜻이다.
- **main은 지금 약 80 GB만 비어 있다.** 그대로 두면 하루쯤 뒤(30런 안팎)에 멈춰서 기다린다. 끝까지 돌리려면 350 GB쯤 더 비워야 한다(런 373 GB + 다른 두 PC의 결과 40 GB + 남겨 둘 20 GB).
- r3090·r7780에는 표의 양 말고도 새 데이터 25 GB가 필요하다. 예전 데이터가 있었다면 그 파일도 옆에 남는다(17 GB).

## 3. r3090·r7780에서 할 일

그 PC에 holosoma 클론과 IsaacSim conda 환경(`hssim`)이 있어야 한다(`source scripts/source_isaacsim_setup.sh`가 되어야 한다). 학습 뒤의 평가에 시뮬레이터를 쓴다.

**먼저 main에서** 데이터 폴더 `x2_grid_data`(25 GB)를 SSD에 담는다. SSD는 FAT32가 아니어야 하고(한 파일이 8 GB다), 두 PC의 결과까지 담으려면 100 GB쯤 비어 있어야 한다. SSD 이름에 빈칸이 있으면 경로를 따옴표로 묶는다.
```bash
bash validation/optional/x2_grid_pcs.sh data /media/<user>/<SSD>
```

**그다음 각 PC에서** holosoma 폴더로 가서 아래 두 줄을 한 번에 붙여 넣는다. 7780에서는 `r3090`을 `r7780`으로 바꾼다(GPU가 이름과 맞지 않으면 스크립트가 멈춘다).
```bash
git fetch origin && git checkout wonwoo && git pull && \
bash validation/optional/x2_grid_pcs.sh renew r3090 /media/<user>/<SSD>
```
코드만 먼저 받아 두지 않는다. 예전 격자가 아직 돌고 있으면 예전 kick2 런이 새 클립으로 평가된다. git이 `Your local changes ... would be overwritten`이라고 하며 멈추면 `git stash`를 한 번 실행하고 다시 붙여 넣는다.

`renew`는 네 가지를 차례로 한다. 몇 분 걸린다.

1. 돌고 있던 예전 격자 작업을 끝낸다. 돌던 런(r3090은 둘까지)은 버려진다. 새 격자에도 있는 런이면 처음부터 다시 돈다.
2. 예전 데이터로 학습한 런과 예전 데이터 파일은 지우지 않고 이름만 바꾼다. 새 파일을 복사하고 md5를 확인한다.
3. 작업 목록을 넣고 워커를 시작한다. 끝난 런은 건너뛴다.
4. 평가까지 끝난 예전 결과(kick2 k070s 시드 4·5, dance1)를 SSD에 묶는다. 예전 largebox 런은 넣지 않는다.

중간에 끊겼으면 같은 명령을 다시 실행한다. 새 격자가 이미 돌고 있으면 아무것도 끝내지 않고 알려 준다.

2분쯤 뒤에 아래 4번의 `status`로 확인한다. `running: training.name …` 줄이 보이면 된다. r3090의 두 번째 런은 10분쯤 뒤에 뜬다. 워커는 백그라운드로 돌아서 터미널을 닫아도 된다. 7780은 노트북이므로 전원을 꽂고 덮개를 열어 둔다. 절전으로 들어가면 학습이 멈춘다. 두 PC에서 다른 GPU 작업은 돌리지 않는다.

## 4. 돌리는 동안

main에서도 같은 명령을 쓴다(`r3090` 자리에 `main`).

- 진행 확인: 큐 위치, 모션별로 끝난 런 수, 살아 있는 워커 수, 남은 디스크, 지금 도는 런이 나온다.
  ```bash
  bash validation/optional/x2_grid_pcs.sh status r3090
  ```
- 학습 하나가 GPU 메모리 약 10 GB, 평가 하나가 약 11 GB를 쓴다. 동시 런 수는 main 3, r3090 2, r7780 1로 고정한다.
- 새 학습이나 평가는 앞의 것이 시작되고 10분이 지나야 시작된다.
- 크래시, 재부팅, `stop` 뒤에는 다시 시작한다. 끝난 런은 건너뛰고, 끊긴 런은 원래 순서대로 처음부터 다시 돈다.
  ```bash
  bash validation/optional/x2_grid_pcs.sh start r3090
  ```
- 다 끝났는데 `status`의 평가 수가 작업 수보다 적으면 실패한 런이 있는 것이다. `start`를 한 번 더 하면 그 런만 다시 돈다.
- NVIDIA 드라이버가 자동으로 업데이트되면 GPU를 못 쓰게 될 수 있다(12/5). 그때는 재부팅부터 한다.
- 로그: 워커는 `validation/logs/x2_grid1226_<PC>_worker*.log`, 런별은 `validation/logs/<런 이름>.<시각>.log`.

## 5. 결과 옮기기 (SSD)

r3090·r7780에서 묶는다. 평가까지 끝났고 전에 묶지 않은 런만 들어가므로 여러 번 나눠 옮겨도 된다. 1번이 끝났을 때 한 번, 다 끝났을 때 한 번을 권한다. 런 하나에 약 230 MB다(체크포인트 91k–100k, 평가 결과, 설정, 로그).
```bash
bash validation/optional/x2_grid_pcs.sh pack r3090 /media/<user>/<SSD>
```
main에서 푼다. 기존 파일은 덮어쓰지 않고, 같은 tar를 두 번 풀어도 된다. 12월 중순에 묶어 둔 예전 kick2 런은 풀 때 이름에 꼬리표 `k070s`가 붙는다.
```bash
bash validation/optional/x2_grid_pcs.sh unpack /media/<user>/<SSD>/x2_grid1211_*.tar
```
푼 것 가운데 이름에 `k070s`가 붙은 런이 있으면 이어서 아래도 실행한다. 그 런의 설정이 아직 기본 클립을 가리키는데, 그 자리에는 이제 1.15배 클립이 있기 때문이다.
```bash
~/.holosoma_deps/miniconda3/envs/hssim/bin/python -B validation/results/x2_reference_rules/kick2_default_20261226/kick2_default.py do unpacked
```
표는 main에서 만든다. 데이터 행 수가 지금 기본 데이터와 다른 런은 넣지 않는다. `--tag k070s`를 주면 예전 kick2 데이터의 표가 나온다.
```bash
python3 validation/optional/x2_grid_table.py
```

## 6. 런 하나의 시간 (main, 3개 동시, 학습 + 평가, 분)

| 방법 | CQL | PRe-CQL | Hong-AW | EPQ | ACL-QL v2 | BC | IQL |
|---|---|---|---|---|---|---|---|
| 시간 | 123 + 17 | 129 + 26 | 167 + 17 | 157 + 17 | 269 + 26 | 83 + 12 | 131 + 13 |

## 7. 바꾸지 말 것

α 격자 {0.3, 1, 2, 3, 5}(`--algo.config.cql-weight`, 5가 preset 기본값)와 시드 1–5, 데이터셋과 보조 파일(md5), PC별 칸 배정, 동시 런 수, 평가 범위(91k–100k, 4096 env)는 정해진 값이다. 바꿔야 하면 먼저 상의한다. 칸을 다른 PC로 옮길 때도 (모션, 시드) 칸 단위로 옮긴다.

보조 파일(`.acl_quality.npz`, `.aw_weights.npz`, `.epq_is_weight.npz`)은 PC마다 새로 만들지 않고 main의 파일을 쓴다. EPQ는 GPU로 최근접 이웃을 찾아서 PC마다 값이 조금 달라질 수 있다.

## 8. 예전 데이터

- **kick2 k070s** (12/11–12/26의 기본): 레퍼런스 `validation/results/x2_reference_rules/kick2/`(md5 746b76f2), 데이터 `offline_data/..._lafan_kick2_..._k070s_s1_dataset.h5`, main의 오프라인 런 31개는 이름에 `k070s`가 붙어 있다. 실물에 올릴 정책과 비교용으로 남겨 두었다. 예전 레퍼런스로 모은 데이터(k070s, k070sp90 등)로 새로 학습할 때는 `--command.setup-terms.motion-command.params.motion-config.motion-file validation/results/x2_reference_rules/kick2/fight1_subject3_frames_5000_5241_mj.npz`를 줘야 한다. 바꾼 내용: `validation/results/x2_reference_rules/kick2_default_20261226/`.
- **largebox rules1210** (12/11–12/21의 기본): main에서는 `/home/cai/holosoma_trash/cleanup_20261221_largebox`에 있다. 후보 데이터 p75, lb_push15/20, lb_ctrl, lb_delay01은 예전 레퍼런스로 모은 것이라, 학습할 때 `--command.setup-terms.motion-command.params.motion-config.motion-file validation/results/x2_reference_rules/largebox/sub3_largebox_003_mj.npz`를 줘야 한다.

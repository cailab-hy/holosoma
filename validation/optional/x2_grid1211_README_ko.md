# X2 α 격자 스윕 (2026-12-11): PC별 할 일

X2 오프라인 RL 격자 405런을 세 PC에 나눠 돌린다. 스크립트는 `validation/optional/x2_grid_pcs.sh`이고, 모든 명령은 repo 루트(`holosoma/`)에서 실행한다.

## 2026-12-21: largebox 데이터 교체 (먼저 읽을 것)

사용자 결정("lb_fwd_lw3로 확정")으로 X2 largebox의 기본 클립, 데이터셋, teacher가 lb_fwd_lw3(수집 seed 1)로 바뀌었다. 파일 이름은 그대로다.

- 기본 클립: `src/holosoma/holosoma/data/motions/x2_ultra_29dof/whole_body_tracking/sub3_largebox_003_mj.npz`. md5가 `d0a6bee8…`에서 `893cff69…`로 바뀌었다.
- 데이터셋: `offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_dataset.h5` (md5 `1f07b6dc…`). 원래 이름은 `..._lb_fwd_lw3_s1_dataset.h5`이다.
- teacher: `logs/teacher/largebox`.
- 메인 PC에서 예전 데이터로 학습한 largebox run 70개(seed 1·2 그리드 44개와 파일럿 26개), 예전 teacher, 예전 데이터셋, 12/11 전송용 tar(`x2_grid1211_data_largebox.tar`)를 휴지통 `/home/cai/holosoma_trash/cleanup_20261221_largebox`로 옮겼다. 목록은 그 폴더의 `MANIFEST.txt`에 있다.
- lb_fwd_lw3 s1 데이터로 이미 학습한 10개(CQL·PRe-CQL α 2·5 seed 1·2, α 3 seed 1)는 그리드 이름으로 바꿨다. 그리드는 이 10개를 건너뛴다.
- kick2·dance1 데이터와 run은 그대로다.
- `x2_grid_table.py`는 예전 데이터로 학습한 largebox run을 세지 않는다. 두 가지로 거른다.
  - run 폴더 시각이 `20261218_212537`(UTC, 한국 시각 12/19 06:25)보다 이른 run은 뺀다.
  - `train.log`에 찍힌 데이터 행 수가 2,521,139가 아닌 run도 뺀다. 예전 데이터는 2,513,701행이다.
  - 뺀 run은 stderr에 나온다.
- 남겨 둔 후보 데이터셋 중 p75, lb_push15/20, lb_ctrl, lb_delay01은 예전 클립(d0a6bee8)으로 모은 것이다. 이 데이터로 오프라인 학습을 하려면 `--command.setup-terms.motion-command.params.motion-config.motion-file validation/results/x2_reference_rules/largebox/sub3_largebox_003_mj.npz`(예전 클립 사본)를 줘야 한다. 이 데이터를 모은 teacher 5개의 설정과 체크포인트는 이 사본을 가리키도록 고쳤다.

### 메인 PC

```bash
DATASETS=x2_largebox bash validation/optional/x2_grid_pcs.sh check
DATASETS=x2_largebox bash validation/optional/x2_grid_pcs.sh start main
```

- 별도 큐를 쓴다: `validation/logs/x2_grid1211_main_x2_largebox`. 작업은 83개(seed 1·2·3, seed 5의 BC·IQL)이고, 이미 끝난 10개가 포함돼 있다.
- `check`는 EPQ 보조 파일이 생기고 `x2_grid1211.md5`의 largebox 줄이 갱신된 뒤에 통과한다. 이 작업은 `x2_largebox_default_sidecars.sh`가 GPU가 빌 때 자동으로 한다(로그 `validation/logs/x2_largebox_default_sidecars.log`).
- `start`/`restart`의 워커는 `offline_train_agent`, `train_agent`, `offline_eval_checkpoints` 중 무엇이든 3개 돌면 기다린다(`MAX_TRAINERS=3`).
  - 다만 이 검사는 시작 직전에 한 번 하고, 그 뒤 최대 120초 잠금을 기다리는 사이에는 다시 보지 않는다. 그래서 워커 둘이 동시에 통과하면 잠깐 넘칠 수 있다.
  - EPQ 보조 파일 계산 같은 스크립트는 세지 않는다.
  - 그러니 kick2 파일럿이 도는 동안에는 파일럿이 끝난 뒤 시작하는 편이 안전하다.

### r3090·r7780 (seed 4·5)

이 PC들은 메인 PC에서 확인할 수 없다. 아래 순서대로 한다.

1. **먼저 돌고 있는 작업을 멈춘다.**
   - `pgrep -af offline_queue.sh`로 워커를 찾아 PID로 끝낸다.
   - 워커만 끝내면 그 워커가 띄운 학습·평가 프로세스는 남는다. `pgrep -af 'offline_train_agent|offline_eval_checkpoints'`로 남은 largebox 프로세스를 찾아 PID로 끝낸다.
   - 예전 데이터 학습이 남아서 끝까지 가면, 그 run이 그리드 이름으로 완성돼 새 큐가 건너뛰게 된다.
   - 예전 데이터로 largebox 작업이 도는 중에 run 폴더를 옮기거나 h5를 덮어쓰면 안 된다.
   - kick2·dance1 작업만 남아 있으면 끝날 때까지 기다려도 된다. 워커가 돌고 있으면 `start`가 거부한다.
2. **예전 데이터로 학습한 largebox run을 휴지통 폴더로 옮긴다(지우지 않는다).** 대상은 이름에 `lafan`과 `fast_sac`이 없는 X2 run이다.
   ```bash
   mkdir -p ~/holosoma_trash/cleanup_20261221_largebox/logs/WholeBodyTracking
   for d in logs/WholeBodyTracking/*-x2_ultra_29dof_wbt_*_seed[1-5]-locomotion; do case "$d" in *lafan*|*fast_sac*) ;; *) mv "$d" ~/holosoma_trash/cleanup_20261221_largebox/logs/WholeBodyTracking/ ;; esac; done
   ```
3. **코드 받기:** `git fetch origin && git checkout wonwoo && git pull`로 받는다. `x2_grid_pcs.sh`(DATASETS, MAX_TRAINERS), `x2_grid_table.py`, `x2_grid1211.md5`(EPQ까지 새 값), 기본 클립이 2026-12-21에 브랜치 `wonwoo`로 커밋·푸시됐다.
   - git으로 관리되는 클립을 손으로 복사하면 나중에 `git pull`이 충돌한다. 그러니 git으로 받는다.
4. **데이터 받기:** 메인 PC에서 새 데이터셋과 보조 파일 3개를 받는다(`.acl_quality.npz`, `.aw_weights.npz`, `.epq_is_weight.npz`). 그 PC의 예전 h5와 보조 파일은 먼저 휴지통 폴더로 옮긴다. 메인 PC에서 전송용 tar를 만드는 명령(EPQ가 끝난 뒤):
   ```bash
   tar -cf /home/cai/x2_grid1211_upload/x2_grid1211_data_largebox.tar offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_dataset.h5 offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_dataset.h5.acl_quality.npz offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_dataset.h5.aw_weights.npz offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_dataset.h5.epq_is_weight.npz
   ```
5. **확인하고 시작한다.** `check`는 클립 md5도 본다.
   ```bash
   DATASETS=x2_largebox bash validation/optional/x2_grid_pcs.sh check
   DATASETS=x2_largebox bash validation/optional/x2_grid_pcs.sh start <pc>
   ```
   작업은 r3090 27개(seed 4), r7780 25개(seed 5)다.

## 무엇을 돌리나

- **격자**: G1과 같다. α {0.3, 1, 2, 3, 5} × 시드 1~5.
  - α는 `--algo.config.cql-weight`다. 5가 preset 기본값이다.
- **방법**:
  - CQL 계열 5개: CQL, PRe-CQL(`aw_cql`), Hong-AW CQL, EPQ, ACL-QL v2.
  - α가 없는 BC, IQL: 시드 1~5.
- **모션 3개**: 확정 데이터셋(2026-12-11부터 기본 파일 이름)을 쓴다.

  | 모션 | 데이터셋 출처 | 설정 |
  |---|---|---|
  | largebox | lb_fwd_lw3 s1 (2026-12-21부터, 그 전은 rules1210) | 허리 48 Nm, PD ±0.64, 손 페널티 −3.0 |
  | kick2 | rules1211 k070s | 허리 48 Nm |
  | dance1 | rules1210 | 허리 48 Nm |

- **런 수**: CQL 계열 375 + BC·IQL 30 = 405런.
- **학습**: 시뮬레이터 없이 학습한다(`SIM_FREE=1`). 런 하나가 GPU 메모리 약 10 GB를 쓴다.
- **평가**: 학습이 끝나면 같은 워커가 마지막 체크포인트 10개(91k~100k)를 4096 env로 평가해 `posthoc_eval.json`에 쓴다.

## 어떤 PC가 무엇을 돌리나

(모션, 시드) 한 칸(CQL 계열 25런)은 한 PC에서만 돈다. 그래서 같은 시드 안의 방법·α 비교는 모두 같은 장비에서 나온다.

| 모션 | 시드 1 | 시드 2 | 시드 3 | 시드 4 | 시드 5 |
|---|---|---|---|---|---|
| largebox | main | main | main | r3090 | r7780 |
| kick2 | main | main | main | r3090 | r7780 |
| dance1 | main | main | r3090 | r3090 | r7780 |

BC·IQL은 칸을 맡은 PC가 같이 돌린다. 단, 시드 5의 BC·IQL은 r7780이 한 번에 하나씩만 돌리므로 main이 맡는다.

| PC 이름 | GPU | 동시 런(워커) | 작업 수 | 예상 소요 |
|---|---|---|---|---|
| `main` (이 PC, 192.168.50.7) | RTX 6000 Ada 48 GB | 3 | 222 (CQL 계열 200 + BC·IQL 22) | 2026-12-11 13:48 시작, 12/20 밤 종료 예상 |
| `r3090` | RTX 3090 24 GB | 2 | 108 (100 + 8) | 시작 후 약 9.2일 (추정 7.7~11.5일) |
| `r7780` | RTX 5000 Ada Laptop 16 GB | 1 | 75 (CQL 계열만) | 시작 후 약 9.9일 (추정 8.2~12.3일) |

- 각 PC의 작업 목록은 `bash validation/optional/x2_grid_pcs.sh jobs <PC 이름>`으로 볼 수 있다.
- 순서는 위 표의 칸 순서다. 칸 안에서는 BC → IQL → α 0.3부터 5까지 × 방법 5개 순으로 돈다.
- main은 시드 1의 세 모션을 먼저 돌린다. 시드 1 전체 결과는 12/15 새벽쯤 나온다.
- r3090·r7780 소요 시간은 측정이 아니라 GPU 성능 비교로 잡은 추정이다. 시작하고 하루 뒤 실제 속도를 보고 다시 계산한다.

런 하나의 시간(main, 3개 동시, 학습 + 평가, 분):

| 방법 | CQL | PRe-CQL | Hong-AW | EPQ | ACL-QL v2 | BC | IQL |
|---|---|---|---|---|---|---|---|
| 시간 | 123 + 17 | 129 + 26 | 167 + 17 | 157 + 17 | 269 + 26 | 83 + 12 | 131 + 13 |

## r3090·r7780 처음 설정

**0. 필요한 것**
- holosoma 클론과 IsaacSim conda 환경(`hssim`). `source scripts/source_isaacsim_setup.sh`가 되어야 한다. 사후 평가에 시뮬레이터가 필요하다.
- 디스크 여유: r3090 약 300 GB, r7780 약 200 GB. 데이터셋 25 GB에, 런마다 체크포인트 100개(약 2.3 GB)가 쌓인다.
- 이 스윕 말고 다른 GPU 작업은 돌리지 않는다.

**1. 코드 받기** (`wonwoo` 브랜치 최신)
```bash
git fetch origin && git checkout wonwoo && git pull
```

**2. main에서 파일 15개(약 24 GB) 복사.** repo 안의 같은 경로에 둔다. 목록과 md5는 `validation/optional/x2_grid1211.md5`에 있다.

| 파일 | 크기 |
|---|---|
| `offline_data/x2_ultra_29dof_wbt_fastsac_episode1m_env256_dataset.h5` (largebox) | 8.2 GB |
| `offline_data/x2_ultra_29dof_wbt_lafan_kick2_fastsac_1m_episode_env256_dataset.h5` | 8.3 GB |
| `offline_data/x2_ultra_29dof_wbt_lafan_dance1_fastsac_1m_episode_env256_dataset.h5` | 8.2 GB |
| 위 데이터셋 3개 각각의 `.acl_quality.npz`, `.aw_weights.npz`, `.epq_is_weight.npz` (9개) | 20~27 MB씩 |
| `offline_data/env_specs/env_spec_135ccd6bd4fdd66f.pt`, `env_spec_72fa080b475916f1.pt`, `env_spec_7f16d40d8374b53d.pt` | 11 KB씩 |

- 사이드카(`.npz`)는 PC마다 새로 만들지 말고 main의 파일을 복사한다. EPQ는 GPU로 최근접 이웃을 찾기 때문에 PC마다 값이 조금 달라질 수 있다.
- `*.epq_knn50.*.npz`(1 GB씩)는 계산용 캐시라 복사하지 않아도 된다.

**3. 확인**: 16줄(2026-12-21에 largebox 클립 줄 추가)이 모두 `OK`여야 한다. 하나라도 다르면 `start`가 시작하지 않는다.
```bash
bash validation/optional/x2_grid_pcs.sh check
```

**4. 시작.** r3090에서:
```bash
bash validation/optional/x2_grid_pcs.sh start r3090
```
r7780에서:
```bash
bash validation/optional/x2_grid_pcs.sh start r7780
```

- 워커는 백그라운드(nohup)로 돌아서 터미널을 닫아도 계속된다.
- 새 학습은 앞 학습이 시작되고 10분 뒤에 시작된다. 그래서 r3090의 두 번째 런은 10분 뒤에 뜬다.
- 로그 위치:
  - 워커: `validation/logs/x2_grid1211_<PC>_worker*.log`
  - 런별: `validation/logs/<런 이름>.<시각>.log`
  - 결과: `logs/WholeBodyTracking/<시각>-<런 이름>-locomotion/`
- wandb는 그 PC에 `.wandb.env`(git에 없음)가 있을 때만 쓴다. 없어도 결과는 각 런 폴더에 그대로 남는다.

## 돌리는 동안

- **진행 확인**:
  ```bash
  bash validation/optional/x2_grid_pcs.sh status r3090
  ```
  큐 위치, 학습·평가가 끝난 런 수가 나온다.
  ```bash
  nvidia-smi
  ```
  학습 하나에 약 10 GB, 평가 하나에 약 11 GB가 보이면 정상이다.
- **동시 실행 수**: main 3, r3090 2, r7780 1로 고정한다.
- **멈췄을 때**: 크래시, 재부팅, NVIDIA 드라이버 자동 업데이트 등이 원인일 수 있다.
  - 12/5에 드라이버 자동 업데이트로 GPU를 못 쓰게 된 적이 있다. 그때는 재부팅부터 한다.
  - 워커가 하나도 안 도는지 확인한 다음(`pgrep -af offline_queue.sh`가 비어 있어야 함) 아래를 실행한다.
    ```bash
    bash validation/optional/x2_grid_pcs.sh restart r3090
    ```
  - 끝난 학습·평가는 건너뛰고, 중간에 끊긴 런은 새 폴더에서 처음부터 다시 돈다.

## 결과 옮기기 (SSD)

- **언제**: 중간(12/16쯤)에 한 번, 끝난 뒤에 한 번. 평가까지 끝난 런 가운데 이전에 묶지 않은 것만 묶이므로 여러 번 나눠 옮겨도 겹치지 않는다.
- **무엇이 들어가나**: 런마다 체크포인트 91k~100k 10개, `posthoc_eval.json`, 평가 로그, 설정, TensorBoard 파일. 런당 약 230 MB이고, 전체는 r3090 약 25 GB, r7780 약 17 GB다.

r3090·r7780에서 SSD 경로를 주면 tar가 SSD에 바로 써진다:
```bash
bash validation/optional/x2_grid_pcs.sh pack r3090 /media/<user>/<SSD>
```
main에서 풀면 `logs/WholeBodyTracking`에 들어간다. 기존 파일은 덮어쓰지 않으므로 같은 tar를 두 번 풀어도 된다:
```bash
bash validation/optional/x2_grid_pcs.sh unpack /media/<user>/<SSD>/x2_grid1211_*.tar
```

- SSD가 FAT32면 4 GB 넘는 파일을 못 쓴다. exFAT, NTFS, ext4를 쓴다.
- 1k~90k 체크포인트(런당 약 2 GB)는 각 PC에 남겨 둔다. 지울지는 격자가 끝난 뒤 정한다.
- 시뮬레이터 없이 학습한 런에는 ONNX가 없다. 배포할 정책은 main에서 `.pt`로 ONNX를 다시 만든다.

## 바꾸지 말 것

α 격자와 시드, 데이터셋과 사이드카(md5), PC별 칸 배정, 워커 수, 평가 범위(91k~100k, 4096 env)는 정해진 값이다. 바꿔야 하면 먼저 상의한다. 칸을 다른 PC로 옮길 때도 (모션, 시드) 칸 단위로 옮긴다.

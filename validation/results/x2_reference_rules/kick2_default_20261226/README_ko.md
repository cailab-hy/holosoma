# kick2 기본을 1.15배 (착지 수정)으로 바꾼 기록 (2026-12-26)

사용자 결정(17:16): "예외로 두자 그리고 지금 다시 3개 pc에서 돌릴 계획짜자 largebox 랑 kick2 기본 다 설정해주고"

- **새 기본:** 킥 1을 1.15배 빠르게 하고 킥 2 착지를 고친 레퍼런스(md5 29f20bba, 409프레임), teacher seed 1, 그 수집 데이터(2,516,114행). 만든 과정: `../kick2_g1like/round10_harder/build/k1flat_r/notes.md`(라운드 10 전체 기록 `../kick2_g1like/round10_harder/README_ko.md`는 main에만 있다). teacher의 킥 2 착지(1.8 m/s · 21°)는 12/16 기준(1.5 m/s · 12°)을 넘지만 이 teacher만 예외로 둔다. 실물에는 올리지 않는다.
- **예전 기본 k070s:** 지우지 않고 `k070s` 꼬리표를 붙여 남겼다(데이터, 보조 파일, teacher, 오프라인 run 31개). 레퍼런스는 `../kick2/`(746b76f2). 실물용 정책 묶음 `logs/teacher/kick2`는 가중치가 그대로이고 안의 경로 문자열만 고쳤다.
- **largebox:** 12/21에 바꾼 lb_fwd_lw3가 그대로 기본이다. 12/26 17:42에 클립·데이터·보조 파일의 md5를 다시 확인했다.

| 파일 | 하는 일 |
|---|---|
| `kick2_default.py` | 바꾸는 도구. `do 1`은 18:36에, `do 2`(마지막 파일럿 네 개와 새 teacher의 이름, `finish_pass2.sh`가 시작)는 21:21에 끝났다. `do unpacked`는 다른 PC에서 온 k070s run을 `unpack`한 뒤에 쓴다 |
| `patch_tools.py` | 계속 쓰는 분석 도구 25개가 새 이름을 읽게 고쳤다 |
| `test_after_switch.sh` | 바꾼 뒤 시뮬레이터에서 체크포인트 하나씩 다시 평가: k070s CQL 5.3 → 5.0 %, 1.15배 PRe-CQL 87.0 → 87.3 % (95k, 4096대) |
| `plan.py` | 세 PC의 시간과 디스크 계산 |
| `review/`, `review2/` | 실행 전과 후의 독립 점검 기록(git에 넣지 않음, main에만 있다) |

- 백업과 목록: `/home/cai/holosoma_trash/cleanup_20261226_kick2_default` (`MANIFEST.txt`, `journal.txt`, `files_before/`).
- 주의: 라운드 1–10의 일회용 스크립트 가운데 기본 클립이나 기본 데이터 이름을 직접 쓰는 것은 이제 1.15배 데이터를 읽는다. 목록은 `review/switch/consumers.txt`(main에만 있다).
- 세 PC에서 할 일: `validation/optional/x2_grid1211_README_ko.md`.

# 수용액 자기조립: `FMBD.assembly`

`FMBD.assembly`는 기존 `Body`·`BodyModel`·`FMBDSystem`·FMBD 적분기 위에서
강체 MC와 유연체 FMBD의 전환, 결합체, 도킹 및 재시작을 관리하는 추가 모듈입니다.
기존 `FMBD.Simulation`의 사용법을 바꾸지 않습니다.

## 시작하기

기본 모듈과 사용자 퍼텐셜은 Torch CPU/CUDA를 사용하며, CuPy 없이 import할 수
있습니다. 현재 실험의 GPU 상주 패킷 구현은 별도의 선택적 호환 경로입니다.
일반 `AssemblySimulation`은 서로 다른 `BodyModel`, 절점 수와 내부 모드 수를 가진
몸체를 함께 처리합니다. 모든 몸체는 같은 Torch device와 부동소수 dtype을 사용하고,
NMA 입력에 residual OU가 없어야 합니다. 몸체별 pose와 modal 상태는 독립적이며,
강체 결합체의 이동도는 각 구성 몸체의 6×6 저항행렬로 계산합니다. 아래의 선택적
최적화 campaign preset은 기존 단일 모델·6HB 구성으로 제한됩니다.

```python
import torch
from FMBD import Body, BodyModel, BodyState, FMBDSystem
from FMBD.assembly import (
    AssemblyOptions, AssemblySimulation, BindingSite, DockingRule,
    PotentialInteraction,
)

model = BodyModel.from_fmbd_data("FMBD_data.pkl", device="cpu")
system = FMBDSystem()
system.add_body("a", Body(model, BodyState.at_reference(model)))
center_b = model.X.new_tensor([100.0, 0.0, 0.0])
system.add_body("b", Body(model, BodyState.at_reference(model, c=center_b)))
```

모델 로드 후에는 겹치지 않는 초기배치와 결합 부위를 설정해야 합니다.
외부 MOR 파일 없이 실행할 수 있는 작은 예제는
[`assembly_custom_potential.py`](../examples/assembly_custom_potential.py)를 참고하세요.
예제의 퍼텐셜과 몸체는 API 설명용이며 DNA의 물리 모델을 대신하지 않습니다.

## 단위와 시간

| 값 | 단위 |
|---|---|
| 좌표·거리·주기 박스 | nm |
| 힘 | pN |
| 에너지·모멘트 | pN nm |
| 회전 | rad |
| FMBD/MC 적분 간격 | ps |
| `time_ps` | ps |
| `time_us`·`end_us` | µs |
| 도킹 dwell·relaxation | ns |
| `wall_limit_s` | 실제 계산시간 s |

`end_us`는 재개 지점부터의 추가 시간이 아니라 **절대 물리 종료시간**입니다.
100 ms까지 실행하려면 `end_us=100_000`을 사용합니다. 계산시간 제한을 따로
사용하지 않으면 `wall_limit_s=None`입니다. wall-time 종료와 물리 목표 도달은
서로 다른 종료 이유로 기록됩니다.
`temperature_K`는 제공한 BodyModel의 Brownian noise 계수 `S`·`S_rigid`를
내보낼 때의 온도와 일치시켜야 합니다. 이 옵션이 모델의 noise 계수를 자동 재보정하지는 않습니다.

## 사용자 퍼텐셜과 힘

`PotentialInteraction`은 MC의 에너지 평가와 FMBD의 힘 계산을 함께 정의합니다.
`energy_fn(geometry, context)`는 스칼라 Torch tensor를 반환하며 단위는 pN nm입니다.
`geometry.positions`와 `geometry.orientations`는 몸체 이름을 키로 하는 절점 좌표와
절점 회전행렬입니다. `geometry.displacement(...)`로 주기경계 최소영상 변위를
구할 수 있습니다.

```python
import torch

def energy(geometry, context):
    d = geometry.displacement("a", 0, "b", 0)
    return 0.5 * 2.0 * ((d * d).sum() - 4.0) ** 2

interaction = PotentialInteraction(
    energy,
    name="example",
    config_key="example.quartic.v1:k=2:r2=4",
    affected_body_ids=("a", "b"),
)
system.add_interaction(interaction)
```

퍼텐셜 함수만 제공하면 autograd로 절점 힘과 공간 좌표계의 절점 모멘트를 구한 뒤
기존 FMBD의 절점 하중 투영을 사용합니다. 회전 의존성이 있으면 `orientations`를
통해 표현해야 회전에 대한 모멘트도 계산됩니다. 함수 내부에서 `.item()`, NumPy
변환 또는 `detach()`로 미분 경로를 끊지 마세요.

해석적으로 계산한 힘이 있다면 `force_fn`을 함께 제공할 수 있습니다. 이 함수는
동일한 `(geometry, context)`를 받아 `NodalWrench` 맵 또는 `InteractionResult`를
반환합니다. 힘·모멘트와 에너지는 같은 cutoff, 주기경계, 제외쌍 및 파라미터를
사용해야 합니다. 직접 일반화 힘을 넣는 기존 `FunctionalInteraction`도 FMBD에서
계속 사용할 수 있습니다.

위 퍼텐셜에 대응하는 해석적 힘은 다음처럼 연결할 수 있습니다.

```python
from FMBD import NodalWrench

def forces(geometry, context):
    d = geometry.displacement("a", 0, "b", 0)
    gradient_d = 4.0 * ((d * d).sum() - 4.0) * d
    fa = torch.zeros_like(geometry.positions["a"])
    fb = torch.zeros_like(geometry.positions["b"])
    fa[0] = gradient_d
    fb[0] = -gradient_d
    return {
        "a": NodalWrench(fa, torch.zeros_like(fa)),
        "b": NodalWrench(fb, torch.zeros_like(fb)),
    }

# energy와 같은 법칙을 제공하는 대체 구성입니다. 기존 interaction과 중복 등록하지 마세요.
analytic = PotentialInteraction(
    energy, force_fn=forces, name="example",
    config_key="example.quartic.v1:k=2:r2=4",
    affected_body_ids=("a", "b"),
)
```

**힘만으로 일반적인 MC 에너지를 복원하지 않습니다.** 기존
`InteractionResult.energy`는 선택적 진단값이며, 보존 퍼텐셜 계약을 대신하지
않습니다. MC에 사용할 상호작용은 명시적인 에너지 평가를 제공해야 합니다.
힘만 제공되거나 전역적인 상호작용은 안전한 FMBD 경로로 처리합니다.

### 범위, cutoff, 상태

- `affected_body_ids`는 상호작용에 참여하는 모든 몸체를 포함해야 합니다.
- `interaction_range_nm`를 지정하면 그 범위 밖에서 에너지와 힘이 **정확히 0**인
  모델임을 선언합니다. 지수 감쇠한다는 이유만으로 유한 cutoff를 선언하면 안 됩니다.
- 일반 사용자 함수의 존재만으로 기존 CUDA 패킷 안에서 자동 고속 실행되지는
  않습니다. 일반 평가 경로와 검증된 전용 GPU 구현을 구분합니다.
- 시간에 따라 외부에서 바뀌는 퍼텐셜은 평형 Metropolis 전제와 다릅니다. 이런
  구동은 MC로 조용히 처리하지 않고 별도 FMBD 구성을 사용하세요.
- `config_key`에는 함수 버전과 물리 파라미터를 식별할 값을 넣습니다. 같은 이름으로
  함수 내용을 바꾼 뒤 같은 체크포인트를 계속 쓰면 물리적으로 다른 실행이 됩니다.
- 출력 또는 체크포인트를 사용하려면 기존 `FunctionalInteraction`을 포함한 모든
  상호작용에 안정적인 `config_key`가 필요합니다. 기존 interaction 객체에도
  `interaction.config_key = "my-force.v1:parameters=..."`처럼 명시할 수 있습니다.
- 지속 상태를 가진 상호작용은 `state_dict()`/`load_state_dict()`로 상태를 저장합니다.
  Python 함수 코드 자체를 체크포인트에 저장하거나 복원하지 않습니다.

## 결합 부위와 도킹 정책

`BindingSite`는 몸체, 절점 인덱스 묶음, 부위 이름 및 호환 종류를 지정합니다.
`DockingRule`은 호환 종류, 진입/도킹/해제 거리와 dwell을 지정합니다.
부위별 점유 상태를 관리하므로 이합체가 되어도 비어 있는 다른 부위는 이후 결합에
사용할 수 있습니다. 부위를 두 개만 정의하면 분지 없는 사슬·고리 모델이 됩니다.

다음처럼 설정과 결합 정책을 전달합니다. 아래 절점 인덱스는 실제 구조의 결합
부위로 바꿔야 합니다. 여러 절점의 대응 거리는 지정한 순서대로 비교합니다.
`docked_nm`는 공통 거리 또는 절점별 거리 tuple로 지정할 수 있습니다.

```python
simulation = AssemblySimulation(
    system,
    options=AssemblyOptions(
        box_nm=2500.0,
        dt_mc_ps=10.0,
        dt_fmbd_ps=5.0,
        post_dock_relaxation_ns=200.0,
        seed=202611092332,
    ),
    binding_sites=(
        BindingSite("a-right", "a", (0,), "R"),
        BindingSite("b-left", "b", (0,), "L"),
    ),
    docking_rules=(DockingRule("R", "L", docked_nm=1.5, dwell_ns=10.0),),
    output_dir="assembly_output",
)
# 긴 생산 실행의 절대 종료조건: 100 ms.
# 이 호출은 실제로 목표까지 실행하므로 API 확인에는 짧은 예제를 사용하세요.
# result = simulation.run(end_us=100_000, wall_limit_s=None)
```

`DockingRule.energy_name`과 `energy_upper_pn_nm`를 함께 지정하면 해당 이름의
보존 퍼텐셜 에너지 조건을 도킹 판정에 추가합니다. 이 값은 그 상호작용의 전체
반환 에너지이므로, 특정 부위의 에너지로 쓰려면 해당 부위용 상호작용을 따로
정의해야 합니다. 거리 판정만으로 도킹을 확정할지, 에너지 조건도 적용할지는
실험 모델에서 명시적으로 선택합니다.

MC와 FMBD는 하나의 물리시계를 공유합니다. 기본 간격은 MC 10 ps와 FMBD 5 ps이며,
FMBD가 활성화된 구간에서는 같은 시간 동안 각 경로를 진행합니다. 단순히 독립
구간의 적분시간을 더해 전체 물리시간으로 계산하지 않습니다.

도킹을 확정한 결합체는 기본적으로 마지막 도킹 시각부터 최소 200 ns 동안
추가 FMBD를 수행합니다. 새 결합이 추가되면 합쳐진 성분의 대기 기한을 갱신하고,
독립 결합체의 기한은 독립적으로 관리합니다. 기한이 지나도 강체화 조건을 통과해야
MC로 넘깁니다. 이 시간은 **평형 도달을 보장하는 판정이 아닙니다**.
relaxation 시작/완료/취소 이벤트를 새 만남이나 새 도킹으로 세지 마세요.

## 결합체 MC 이동도와 근사

결합체는 단일체의 확산계수를 그대로 재사용하지 않습니다. 각 구성체의 6×6 저항을
공통 기준점으로 이동·회전해 합산한 뒤 역행렬로 결합체 이동도를 구합니다. 병진과
회전의 교차항을 포함하고, 결합체 형상에서 center of mobility를 계산합니다.
강체 MC 동안에는 내부 modal 좌표와 상대 형상을 고정합니다.

이 저항 합산은 구성체 사이 hydrodynamic interaction을 포함하지 않는 근사입니다.
MC의 상호작용은 에너지에 따른 수락·거절로 반영하며, 힘에 따른 drift를 별도로
중복 추가하지 않습니다. FMBD에서는 기존 적분기가 힘과 이동도를 사용합니다.

현재 실험 호환 FPT 경로는 등방화한 병진과 별도 회전을 사용하는 추가 근사입니다.
사용자 퍼텐셜에 대한 무상호작용 영역이 확인되지 않으면 FPT/원거리 생략을
적용하지 않습니다. 유한 스텝에서의 동역학 정확도와 실험 결합률 일치는 별도 검증
사항입니다.

## 출력과 재시작

기본 구조 출력은 `system.cif`/`system.psf`와 `final_structure.cif`/`.psf`입니다.
모든 레코드는 coarse FE 절점 하나이며, 바디 번호는 등록 순서 `0, 1, 2, …`로
mmCIF body-map과 PSF SEGID에 보존됩니다. 결합·강체화 후에도 번호는 유지됩니다.
mmCIF 좌표는 Å, 기존 DCD는 nm입니다. 함께 생성되는 `load_vmd.tcl`을 source한 뒤
`fmbd_load /path/to/output initial 1 nm`로 읽으면 단위·주기 박스와 FE 연결선이 맞춰집니다.
일반 API와 GPU campaign의 새 출력에 적용하며 기존 파일·DCD 순서·로그·적분은 바꾸지 않습니다.
자세한 형식과 호환 PDB 선택은 [구조 출력 안내](structure_output.md)를 참고하세요.

궤적 기록과 뷰어용 DCD 게시는 분리됩니다. 모든 프레임은 기존 시점에
append-only `.trajectory.dcd.stream`에 기록하고, 공개 `trajectory.dcd`는
백그라운드에서 완성된 프레임까지만 복사하여 원자적으로 교체합니다.
복사가 진행 중이면 새 복사 요청은 쌓지 않습니다. 그동안 추가된 프레임도
저널에 남으며 다음 게시 또는 최종 게시에 포함됩니다.

`AssemblyOptions.dcd_publish_min_interval_s=60.0`과
`dcd_copy_budget_fraction=0.05`가 기본 정책입니다. 직전 복사에 걸린 시간이
길면 게시 간격을 더 늘려 복사 작업의 시간 비율을 약 5%로 관리합니다.
이는 디스크 경합이나 전체 실행 오버헤드의 엄밀한 상한을 보장하지 않습니다.
진행 로그·체크포인트·프레임 기록 간격과 물리 적분 간격은 이 정책과 독립적입니다.
정상 종료 시에는 진행 중 복사를 기다린 뒤 최종 프레임 전체를 게시합니다.

```python
options = AssemblyOptions(
    dcd_publish_min_interval_s=60.0,
    dcd_copy_budget_fraction=0.05,
)
```

GPU 호환 경로에서는 같은 이름을 `CampaignAssemblySimulation`의 `config`에
전달합니다. 게시 정책만 바꿔 체크포인트를 이어갈 수 있습니다. 현재 실행에
출력 정책 재로드 기능이 없다면 정상 저장·종료 후 새 출력 디렉토리에서
이어가야 하며, 이전 궤적 구간을 덮어쓰지 않습니다.

혼합 실행의 스텝 수는 고정 FMBD 스텝 수와 다릅니다. 이벤트와 출력은 물리시간을
함께 기록하므로, DCD 프레임의 시간은 대응하는 시간 기록을 사용하세요.
체크포인트에는 몸체 상태 외에 클러스터, 결합·점유, 공통 시계, 대기 기한과
난수 상태가 포함됩니다.

재시작할 때는 동일한 모델과 상호작용을 Python에서 다시 구성한 뒤 저장 상태를
읽습니다. 모델·상호작용·정책의 식별이 다르면 자동으로 다른 물리를 이어 붙이지
않습니다. 출력은 새 디렉토리에 저장하고 이전 실행의 궤적을 덮어쓰지 마세요.
체크포인트는 신뢰할 수 있는 파일만 읽어야 합니다.

```python
simulation.save_restart("assembly_output/restart.pt")

# 같은 모델·상호작용·정책으로 만든 새 AssemblySimulation이어야 합니다.
# restored = build_simulation(output_dir="assembly_output_resume")
# restored.load_restart("assembly_output/restart.pt")  # initialize/run 전에 호출
# restored.run(end_us=100_000, wall_limit_s=None)
```

기존 실험 GPU 실행을 옮기는 호환 경로는 현재 capture/Morse/DH 설정을 보존하는
용도입니다. 임의 퍼텐셜을 최적화된 CUDA 수식 대신 자동 삽입하는 인터페이스가
아닙니다. 현재 동일 `BodyModel` 가정과 최대 128개 몸체 한계도 이 경로의 제약입니다.
일반 모듈과 호환 경로는 별도 백엔드로 선택하며, 실행 중인 실험의 파일·설정·난수
상태를 패키지 import 시 변경하지 않습니다.

## 기존 GPU 실행의 패키지 호환 경로

현재 실험의 capture/Morse/DH 퍼텐셜을 그대로 사용할 때는 별도 extra를 선택합니다.
기존 Torch 설치 및 드라이버와 호환되는 CuPy/CUDA 조합을 사용하세요.

```bash
python -m pip install -e ".[assembly-cuda12]"
# CUDA 13용 환경에서는 assembly-cuda13을 선택합니다.
```

```python
from FMBD.assembly import CampaignAssemblySimulation

simulation = CampaignAssemblySimulation(
    model_path="FMBD_data.pkl",  # 현재 프리셋의 882-node six-helix 모델
    output_dir="campaign_output",  # 새 디렉토리
    config={
        "n_units": 47,
        "box_nm": 2500.0,
        "end_us": 100_000.0,
        "wall_limit_s": None,
        "post_dock_relax_ns": 200.0,
    },
)
# simulation.run()  # 실제 100 ms 물리시간까지 진행하는 생산 실행
```

이 클래스의 생성자는 선택적 CUDA 런타임을 초기화하고 초기 출력을 생성합니다.
일반 `FMBD.assembly` import만으로는 CUDA 환경·DLL 경로를 바꾸지 않습니다.
`config`는 기존 실험의 키를 사용하므로 일반 `AssemblyOptions`의
`post_dock_relaxation_ns`와 여기의 `post_dock_relax_ns`를 구분하세요.

기존 실험 또는 패키지 호환 경로의 체크포인트는 다음처럼 이어갑니다.

```python
resumed = CampaignAssemblySimulation.from_checkpoint(
    "previous_output/restart.pt",
    "campaign_output_resume",
    model_path="FMBD_data.pkl",
    config_overrides={"end_us": 100_000.0, "wall_limit_s": None},
)
# resumed.run()
```

재개 시 모델 해시와 물리 설정을 확인하고 q/R/c/시계 전달 결과를
`restart_transfer.json`에 기록합니다. 종료조건·출력 간격·장치 이외의 물리 정책을
기존 체크포인트와 다르게 바꾸지 않습니다. 누적 CuPy RNG 호출 기록 복원에는
시간이 걸릴 수 있으며, 정확한 난수 재현에는 호환되는 CuPy/CUDA 환경이 필요합니다.
고속 호환 경로와 일반 Torch 경로 사이의 궤적 비트 단위 동일성은 주장하지 않습니다.

## 검증할 때 확인할 항목

에너지–힘의 유한차분 일치, 회전 모멘트의 부호, cutoff와 주기경계, MC/FMBD 공통
시계, 도킹 dwell, 성분 합류 후 relaxation 기한 및 재시작 연속성을 확인합니다.
성능 비교는 같은 모델·물리구간과 상호작용 경로에서 수행해야 하며, 중첩된
inclusive 함수 시간을 단순 합산하거나 짧은 MC 측정을 전체 자연실행 배율로
해석하지 않습니다.


### 오류 도중 체크포인트 보호

MC 10 ps / FMBD 2×5 ps 같은 한 공통 구간의 일부만 진행한 상태에서 오류가 나면,
그 상태를 이전 물리시계의 정상 restart로 저장하지 않습니다. 마지막 유효한
`restart.pt`를 유지하고 summary에 `state_consistent=false`,
`checkpoint_preserved=true`를 기록합니다. 이 경우 재개 기준은 progress가 아니라
보존된 checkpoint의 시각입니다. Observer callback처럼 완성된 공통 구간 이후의
오류는 완성된 상태를 저장할 수 있습니다.


### 구현 검증 범위

새 퍼텐셜·재시작·호환 백엔드 테스트와 기존 API의 CPU 회귀를 수행했습니다.
NumPy/Torch가 함께 로드되는 환경에서는 검증 프로세스에
`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`,
`MKL_THREADING_LAYER=SEQUENTIAL`을 설정했습니다. 이는 검증 프로세스 설정이며,
패키지 import가 사용자 환경을 변경하지 않습니다.

```bash
python -m pytest tests -q -p no:cacheprovider -k "not cuda and not gpu"
```

설치용 wheel의 모듈 포함 여부, 선택적 CuPy/SciPy 없이 import, 짧은 CPU 예제의
DCD/PDB/restart 저장과 재개도 별도로 확인했습니다. 호환 백엔드의 CUDA 수식
문자열은 원본과 해시 비교했습니다. 실행 중인 연구 시뮬레이션을 유지하기 위해
이번 통합 검증에서는 GPU 커널 실행·동일 구간 성능 비교를 수행하지 않았습니다.


## 명시적 24HB 토폴로지의 최신 GPU 상주 경로

0.4부터 `AcceleratedAssemblySimulation`은 실제 끝단 절점 순서와 내부력 factory를 받습니다.
7247-node/24-pair 유닛에 64-sweep resident MC와 cached-radius FPT를 적용할 수 있습니다.
[API·가정·검증](accelerated_assembly.md)을 참고하세요. 기존 882-node 전용 프리셋은 별도로 유지합니다.

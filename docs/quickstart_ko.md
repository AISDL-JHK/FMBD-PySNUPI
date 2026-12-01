# FMBD-SNUPI 빠른 시작 안내

`FMBD-SNUPI`는 PySNUPI가 미리 계산한 reduced-order body 데이터를 받아
유연한 다물체 Brownian dynamics를 수행하는 독립 runtime입니다. 기본 선형
runtime은 PySNUPI를 MOR artifact 전처리기로만 사용합니다. 선택적 비선형 FE
내부력은 실행 중에도 PySNUPI와 CuPy를 사용하며, 아래 6절에서 선택합니다.

배포 패키지 이름은 `FMBD-SNUPI`이고 Python import namespace는 `FMBD`입니다.

## 1. 설치

프로젝트 root에서 실행합니다. 기본 runtime은 CPU와 CUDA 모두 Torch를
사용합니다.

```bash
python -m pip install -e ".[trajectory]"
```

`trajectory` extra는 궤적 읽기·검토를 위한 MDAnalysis를 설치합니다.
mmCIF/PSF/DCD 출력 자체는 `python -m pip install -e .`만으로 가능합니다.

CUDA에서는 서버 드라이버와 CUDA runtime에 맞는 Torch를 먼저 설치한 뒤
FMBD-SNUPI를 설치합니다. 실행 device는 모델을 읽을 때 지정합니다.

```python
model = BodyModel.from_fmbd_data("FMBD_data.pkl", device="cuda:0")
```

중간에 개발했던 NumPy/CuPy backend는 `FMBD.legacy_numpy_cupy` 아래에
보존되어 있습니다. 재현 목적으로 사용할 때만 `legacy-numpy-cupy`,
`legacy-cuda12`, `legacy-cuda13` extra를 설치합니다.

## 2. PySNUPI FMBD artifact 준비

PySNUPI의 FMBD input 예제가 생성한 `FMBD_data.pkl`을 직접 읽습니다.

```python
from FMBD import BodyModel

model = BodyModel.from_fmbd_data("FMBD_data.pkl", device="cpu")
```

반복해서 배포할 때는 `model.save("rotor.bodyrom")`으로 FMBD 자체
versioned artifact를 만들고 이후 `BodyModel.load(...)`로 읽을 수도 있습니다.

## 3. 최소 application 구조

전체 템플릿은 [baseline_two_body.py](../examples/baseline_two_body.py)에
있습니다. 기본 순서는 아래와 같습니다.

```python
import torch

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model_a = BodyModel.from_fmbd_data("body_a/FMBD_data.pkl", device=device)
model_b = BodyModel.from_fmbd_data("body_b/FMBD_data.pkl", device=device)

system = FMBDSystem()
system.add_body("a", Body(model_a, BodyState.at_reference(model_a)))
system.add_body("b", Body(model_b, BodyState.at_reference(model_b)))

system.add_interaction(DebyeHuckelInteraction("a", "b", charge=0.7))

simulation = Simulation(system, protocol, integrator, observers=[...])
simulation.run()
```

`BodyModel`은 불변 데이터이고, `BodyState(q, R, c)`는 매 step 변하는
modal deformation, rotation, translation입니다. 동일 `BodyModel`로 여러
`Body`를 만들 수 있습니다.

PySNUPI가 생성한 입력은 변환 없이 바로 읽습니다.

```python
model = BodyModel.from_fmbd_data("FMBD_data.pkl", device=device)
```

## 4. Interaction 추가

Morse selected pair:

```python
system.add_interaction(
    MorsePairInteraction("a", "b", pairs, epsilon=42.2, a=2.475, r0=0.3831)
)
```

일반 Debye–Hückel interaction:

```python
system.add_interaction(
    DebyeHuckelInteraction(
        "a", "b",
        charge=0.7,
        concentration_key="Mg_mM",
        cutoff_multiplier=4.0,
        skin=2.0,
        excluded_nodes_a=excluded_a,
        excluded_nodes_b=excluded_b,
    )
)
```

농도는 `PiecewiseProtocol`이 매 step `context.environment["Mg_mM"]`에
넣습니다. Debye–Hückel interaction은 이 값을 이용해 Debye length와
Verlet neighbor list를 자동으로 갱신합니다.

결합 노드의 **상보적인 쌍만** 반발에서 제외하려면 `excluded_pairs`를 사용합니다.
각 행은 body `a`, body `b`의 0-based 노드 번호입니다.

```python
system.add_interaction(DebyeHuckelInteraction(
    "a", "b", charge=0.7,
    excluded_pairs=linker_pairs,  # 예: [[a_h0, b_h0], ..., [a_h5, b_h5]]
))
```

`excluded_nodes_a/b`는 해당 노드와 상대 body의 모든 노드 사이 반발을 제거합니다.
`excluded_pairs`는 지정한 쌍만 제거하므로 주변 DNA와의 반발은 유지됩니다.
GPU에서는 이웃 목록 생성 시에만 pair exclusion을 필터링합니다.
실행 중 exclusion을 바꾸면 interaction의 `initialize`를 다시 호출해야 합니다.

결합부 주변까지 제외하려면 **의도한 밀착 형상**에서 두 접합부의 영역을 정하고
그 영역 사이의 쌍을 고정합니다. 아래의 6 nm는 사용자가 선택하는 영역 크기입니다.

```python
from FMBD.interaction import docked_interface_exclusions

interface_pairs = docked_interface_exclusions(
    docked_x_a, docked_x_b, linker_pairs, radius_nm=6.0,
)
system.add_interaction(DebyeHuckelInteraction(
    "a", "b", excluded_pairs=interface_pairs,
))
```

각 body에서 결합 노드 중 하나와 반경 이내에 있는 노드들을 선정한 뒤,
두 영역 사이의 모든 쌍을 제외합니다. 각 영역과 상대 body의 나머지 부분 사이에는
반발이 유지됩니다. 임의 초기 배치나 매 스텝 좌표로 이 목록을 다시 만들지 않습니다.
여러 접합부가 있으면 각 접합부의 밀착 형상에서 따로 산정하고 목록을 합칩니다.

### 여러 body의 거리 기반 결합을 한 배치로 계산

`BatchedBindingInteraction`의 각 행은 `(body_a, node_a, body_b, node_b)`입니다.
모든 후보 body/접합부의 상보적인 노드 쌍을 **한 인스턴스**에 넣습니다.
아래 준비용 반복문은 적분을 시작하기 전에 한 번 실행합니다.

```python
from FMBD import BatchedBindingInteraction

binding_rows, binding_rest = [], []
for a, b in candidate_body_pairs:
    for (i, j), r0 in zip(linker_pairs, docked_rest_distances_nm):
        binding_rows.append((a, int(i), b, int(j)))
        binding_rest.append(float(r0))

system.add_interaction(BatchedBindingInteraction(
    pairs=binding_rows,
    rest_distance_nm=binding_rest,
    width_nm=1.0, depth_kbt=2.0, temperature=300.0,
    switch_on_nm=4.0, cutoff_nm=6.0,
))
```

각 쌍의 에너지는 `-kBT log(1 + expm1(depth_kbt) S(r)
exp(-(r-r0)^2/(2 width_nm^2)))`입니다. 4–6 nm 구간의 C3 스위치와
그 도함수까지 힘에 포함합니다. 모든 쌍의 거리와 힘은 Torch 배열로 함께 계산하며,
반복되는 접합 노드의 힘을 합산한 뒤 body별 힘·토크·모드 힘으로 직접 투영합니다.
서로 다른 노드·모드 개수의 body도 같은 device/dtype에서 사용할 수 있습니다.
에너지는 diagnostics를 요청할 때만 계산합니다. 위 파라미터는 시험용 값입니다.

이 interaction은 DH 제외 목록을 변경하지 않습니다. 접합부별 고정 제외 목록은
앞 절처럼 별도로 설정합니다. 결합 후보/물성/모델을 변경하면 다시 초기화합니다.
여러 후보가 같은 결합 자리를 공유할 때의 단일 점유 제한이나 MC–FMBD 전환은
이 연속 퍼텐셜이 아닌 조립 컨트롤러에서 정해야 합니다.

### DH를 포함한 밀착 평형 보정

인력 단독의 최소 거리에 도달해도 주변 노드의 DH 반발은 남을 수 있습니다.
`DockingMorseParameters`를 지정하면 넓은 포획 퍼텐셜에 짧은 거리의 Morse
항을 더합니다. 모든 후보의 인력·반발·모드 투영은 기존 Torch 배치에서 처리합니다.

```python
from FMBD import calibrate_docking_morse, BatchedBindingInteraction

# xa, xb: 의도한 밀착 상태의 전역 노드 좌표
# pairs: 그 연결면의 (node_a, node_b) 배열
# force_b, torque_b: 이 상태에서 DH 등 기존 상호작용이 B에 가하는 힘·토크
# origin_b: torque_b를 계산한 전역 기준점
calibration = calibrate_docking_morse(
    xa, xb, pairs,
    force_on_b_pN=force_b,
    torque_on_b_pN_nm=torque_b,
    torque_origin_b_nm=origin_b,
    depth_kbt=8.0, inverse_range_nm=3.0,
    switch_on_nm=1.0, cutoff_nm=2.0,
)
binding = BatchedBindingInteraction(
    [("a", int(i), "b", int(j)) for i, j in pairs],
    rest_distance_nm=calibration.target_distances_nm,
    depth_kbt=8.0, width_nm=1.0,
    docking=calibration.parameters,
)
system.add_interaction(binding)
```

Morse 항은 `D*(exp(-2*a*(r-rm))-2*exp(-a*(r-rm)))`에 별도의 C3
스위치를 곱한 형태입니다. 에너지와 힘에 스위치 미분을 모두 포함합니다.
보정기는 목표 자세에서 힘·토크를 상쇄하는 인장력을 구하고, 그 인장력이
작용하도록 Morse 단독 최소점 `rm`을 목표 간격보다 작게 설정합니다.
`docking=None`은 기존 포획 항만 사용합니다. Morse 항의 깊이는 포획 항에
추가되는 값이며, 두 깊이의 합이 기존 결합 자유에너지를 보존하지는 않습니다.

보정은 준비 단계의 CPU/SciPy 계산입니다. 준비 환경에는
`pip install -e ".[calibration]"`으로 선택 의존성을 설치할 수 있습니다.
보정된 파라미터를 사용하는 Torch 실행 환경은 SciPy가 없어도 됩니다.
실행 중에는 정전기를 상쇄하는
동적 외력을 추가하지 않고, 보정된 고정 퍼텐셜과 DH를 각각 계산합니다.
기하·염농도·전하·DH 제외 목록이 바뀌면 다시 보정합니다. 기준점에서의
힘·토크 균형은 전체 형상에 대한 안정성이나 유한온도 평균 거리를 보장하지
않으므로, 합산 곡률과 내부 모드 이완도 확인해야 합니다. 이 파라미터들은
주어진 거친 모델의 평형 보정용이며 9nt 결합 친화도의 실험적 추정값은 아닙니다.

### MC–FMBD 자기조립 전환

`FMBD.assembly.AssemblySimulation`이 기존 `FMBDSystem` 위에서 MC/FMBD의
공통 물리시계와 전환, 도킹·해제 및 도킹 후 relaxation을 관리합니다.
결합 부위와 도킹 조건은 `BindingSite`·`DockingRule`로 전달합니다.
유한 범위를 명시한 보존 퍼텐셜은 상호작용 범위 밖에서 MC를 사용할 수 있고,
힘만 제공되거나 상호작용 범위가 알려지지 않은 경우에는 관련 body를 FMBD로
유지합니다. 진단용 에너지 값을 MC 에너지로 자동 해석하지 않습니다.

일반 Torch 경로와 기존 가속 프리셋의 전환 조건·시간 간격·이동도 근사 및
검증 범위는 [자기조립 모듈 가이드](assembly.md)에 설명되어 있습니다.
여기서 사용한 확산 MC의 유한 시간 간격이 실험 결합률이나 정확한 최초 도달
시간을 보장하지는 않습니다.

새 물리는 `compute(system, context, diagnostics)`가 `InteractionResult`를
반환하도록 작성한 뒤 `system.add_interaction(...)`으로 넣습니다.

## 5. mmCIF/PSF/DCD 출력

```python
from FMBD import MMCIFTopologyWriter, DCDTrajectoryWriter
observers = [
    MMCIFTopologyWriter("output/system.cif"),
    DCDTrajectoryWriter("output/trajectory.dcd", every=1000),
]
```

기본 구조 형식은 coarse mmCIF이며, FE 절점 하나를 좌표 하나로 저장합니다.
기본 writer는 mmCIF와 동일 순서의 PSF 연결 topology, `load_vmd.tcl`을 만듭니다.
일반 `Simulation(..., output_dir=...)`도 구조 observer를 따로 지정하지 않으면
`system.cif` writer를 등록합니다. 조립 API는 초기·최종 구조를 모두 자동 기록합니다.

mmCIF 좌표는 표준 Å, 내부 상태와 기본 DCD는 nm입니다. VMD에서는 다음처럼
생성된 로더를 사용해 좌표와 주기 박스의 단위를 함께 맞춥니다.

```tcl
source /path/to/output/load_vmd.tcl
fmbd_load /path/to/output initial 1 nm
```

마지막 인자를 `angstrom`으로 바꾸면 Å로 표시합니다. PSF에서 FE/crossover
연결선과 숫자 SEGID를 읽으며 거리 기반 bond guessing을 사용하지 않습니다.
`segid 26`으로 27번째 body를 선택할 수 있습니다. 일부 body의 원래 번호도 유지할 수 있습니다.

```python
MMCIFTopologyWriter("subset.cif", body_ids={"u2": 2, "u42": 42})
```

mmCIF의 body-map, node helix 정보와 연결 표는 큰 시스템에도 보존됩니다.
명시적 `PDBTopologyWriter`는 99,999절점 이하의 호환용 선택으로 남아 있고,
기존 nm 좌표·numeric SEGID 동작은 유지합니다. 이전 파일은 자동 변환하지 않습니다.
상세 API·단위·호환성은 [기본 구조 출력 안내](structure_output.md)를 참고하세요.

실시간 DCD는 `.<파일명>.stream`에 프레임을 기록하고, 완전한 기록의
snapshot을 `trajectory.dcd`로 원자적으로 교체합니다. 프레임마다 기록
파일을 flush하고 닫으므로 메모리에 전체 궤적을 누적하지 않습니다.
mmCIF/PSF/DCD를 쓰는 데 MDAnalysis는 필요하지 않습니다.

`every`는 적분 스텝 기준 저장 간격이며, `publish_every`는 저장 프레임
기준 Viewer용 DCD 갱신 간격입니다. 기본 `publish_every=10`이고 초기·최종
상태는 별도로 갱신합니다. `publish_every=1`이면 저장할 때마다 갱신하지만,
긴 궤적에서는 파일 복사 비용이 커질 수 있습니다. 모든 프레임은 갱신
간격과 무관하게 기록 파일에 남습니다.

Windows Viewer가 공개 DCD를 잠그면 기존 snapshot을 유지하고 다음 갱신을
재시도합니다. 적분과 프레임 기록은 계속됩니다. 최신 snapshot은 Viewer에서
파일을 다시 열어 확인합니다. 종료 시에도 잠겨 있으면 전체 궤적을
`trajectory_complete.dcd`로 추가 발행합니다.

## 6. 적분기 선택

기본값은 중간 형상에서 힘을 다시 계산하는 midpoint Brownian입니다.

```python
integrator = OverdampedFMBDIntegrator(
    dt=5.0,
    options=IntegratorOptions(scheme="midpoint_brownian"),
)
```

기존 Euler Brownian 결과를 재현할 때는
`IntegratorOptions(scheme="euler_brownian")`을 사용합니다. midpoint는
`Simulation`을 통해 실행하면 중간 형상 재구성과 force 재평가가 자동으로
수행됩니다.

### 선형 ROM / 비선형 FE 투영 내부력 선택

시간 적분 방식(`scheme`)과 내부 힘 모델은 별도로 선택합니다.

| 내부 힘 | 설정 | 시간 적분 |
| --- | --- | --- |
| 기본 선형 ROM `-Kq` | `internal_force_model` 생략 | Euler / midpoint |
| 비선형 FE 힘 조립 후 모드 투영 | 몸체별 `PySNUPIFixedPairInternalForce` 등록 | Euler / midpoint |

이미 구성한 `system`의 NMA-only 몸체 `a`, `b`에 같은 FE 모델을 적용하는 예입니다.

```python
from FMBD import PySNUPIFixedPairInternalForce

law = PySNUPIFixedPairInternalForce(
    "FMBD_data.pkl", "static_state.pysnupi.h5", device=0,
)
integrator = OverdampedFMBDIntegrator(
    dt=5.0,
    options=IntegratorOptions(
        scheme="midpoint_brownian",  # 또는 "euler_brownian"
        internal_scheme="nma",
    ),
)
simulation = Simulation(
    system, protocol, integrator,
    internal_force_model={"a": law, "b": law},
)
```

등록한 몸체는 기존 `-Kq`를 비선형 투영 힘으로 **교체**하며 중복해서 더하지
않습니다. 같은 provider를 공유하는 몸체는 배치 평가합니다. midpoint는 중간
형상에서도 비선형 힘을 다시 평가합니다. 이때 `internal_scheme="nma"`는
평균힘·resPOD-OU 보정을 추가하지 않는다는 뜻이며 선형 힘을 강제하지 않습니다.

현재 FE provider는 CUDA float64와 동일한 reference·기저를 가진 NMA-only
모델을 요구합니다. residual POD가 들어 있는 export는 명시적으로 제거해야 하며,
위 옵션만으로 제거되지 않습니다. 정전기 페어 목록은 초기화 때 고정하고 각
페어의 현재 거리로 힘을 평가합니다. 기존 모드 기저·이동도·잡음은 유지합니다.
설치 extra, 모델 준비, 에너지 진단과 재시작의 제한은
[비선형 내부력 가이드](nonlinear_internal_forces.md)를 참고하세요.

## 7. 예제 실행

`examples/baseline_two_body.py`의 두 `FMBD_data.pkl` 경로와 node pair를 실제
입력으로 바꾼 뒤 project root에서 실행합니다.

```bash
python examples/baseline_two_body.py
```

예제는 사용 가능한 CUDA device를 우선 선택하고, 없으면 CPU로 실행합니다.
실행 중 `output/simulation.log`,
`output/system.cif`/`system.psf`, `output/trajectory.dcd`가 순차적으로 기록됩니다.

## 주의 사항

- 모든 body와 interaction은 같은 device/dtype을 사용해야 합니다.
- `dynamic=False`인 body는 interaction과 output에는 참여하지만 적분되지
  않으므로 stator/fixed obstacle에 사용할 수 있습니다.
- full production 실행 전에는 Brownian noise를 끄고 짧은 deterministic
  regression을 먼저 수행하세요.
- package import는 대소문자를 구분합니다: `from FMBD import ...`.


## 수용액 자기조립 추가 모듈

기존 `FMBDSystem`을 `FMBD.assembly.AssemblySimulation`에 전달하면 강체 MC와
FMBD 전환, 결합체 이동도, 결합 부위·도킹·해제, 도킹 후 relaxation 및 재시작을
관리할 수 있습니다. 커스텀 상호작용은 `PotentialInteraction`에 에너지 함수를
제공하거나 일치하는 해석적 힘을 함께 제공합니다.

설치 옵션, 단위, API와 예제는 [자기조립 가이드](assembly.md)를 참고하세요.
기존 가속 실험은 별도 `CampaignAssemblySimulation` 호환 경로로 제공됩니다.

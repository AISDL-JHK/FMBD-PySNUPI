# 선택적 비선형 내부력

FMBD의 기본 내부 복원력은 `-Kq`입니다. `Simulation.internal_force_model`에
몸체별 구성 모델을 등록하면 해당 몸체의 내부력만 교체할 수 있습니다.
기존 외부 `Interaction`, 강체 pose, 모드 이동도·잡음, 적분기 및 observer는
그대로 사용합니다. 등록하지 않은 몸체는 기존 선형 내부력을 사용합니다.

이 문서의 `PySNUPIFixedPairInternalForce`는 **실제 비선형 FE 힘을 조립하고
현재 모드 공간에 투영하는 선택적 CUDA 백엔드**입니다. 학습된 힘 surrogate나
새 비선형 좌표 차트가 아니며, 전체 FE 자유도를 시간 적분하는 방식도 아닙니다.

## API와 사용 형태

```python
from dataclasses import replace
import torch
from FMBD import (
    Body, BodyModel, BodyState, FMBDSystem, Simulation,
    IntegratorOptions, OverdampedFMBDIntegrator,
    PySNUPIFixedPairInternalForce,
)

model = replace(
    BodyModel.from_fmbd_data("FMBD_data.pkl", device="cuda:0", dtype=torch.float64),
    respod_psi=None, respod_ou_rho=None, respod_ou_sigma=None, closure_dt_ps=None,
)
# 현재 FE adapter는 residual POD가 없는 NMA 모델을 사용합니다.
system = FMBDSystem()
system.add_body("a", Body(model, BodyState.at_reference(model)))
system.add_body("b", Body(model, BodyState.at_reference(model)))

law = PySNUPIFixedPairInternalForce(
    "FMBD_data.pkl",
    "static_state.pysnupi.h5",
    device=0,
    check_geometry=True,
)

integrator = OverdampedFMBDIntegrator(
    5.0,
    IntegratorOptions(scheme="euler_brownian", internal_scheme="nma"),
    generator=torch.Generator(device="cuda:0").manual_seed(123),
)
simulation = Simulation(
    system, protocol, integrator,
    internal_force_model={"a": law, "b": law},
    observers=observers,
    output_dir="output_nonlinear",
)
# simulation.run(n_steps=40_000)  # 5 ps × 40,000 = 200 ns
```

`protocol`과 `observers`는 기존 FMBD API로 구성합니다. 위 두 몸체의 겹치지 않는
초기배치와 외부 결합/접촉 상호작용도 application에서 설정해야 합니다.
`BodyModel`과 FE reference는 동일한 형상·노드 순서·모드 기저를 사용해야 합니다.
입력 불일치를 묵시적으로 보정하거나 새 NMA로 교체하지 않습니다.

`InternalForceModel`과 백엔드는 다음 경로에서도 사용할 수 있습니다.

```python
from FMBD.constitutive import InternalForceModel, PySNUPIFixedPairInternalForce
```

CuPy, SciPy 및 PySNUPI는 선택적 FE 백엔드를 실제 구성할 때 필요합니다.
PySNUPI를 로컬에서 설치하거나 해당 소스를 import할 수 있는 환경을 먼저 준비하세요.
이 extra가 PySNUPI 소스를 자동으로 설치하지는 않습니다.

```bash
python -m pip install -e ".[nonlinear-cuda12]"
# CUDA 13 환경에서는 nonlinear-cuda13을 선택합니다.
```

현재 FE 백엔드는 CUDA float64만 지원하며 CPU나 선형 모델로 자동 대체하지 않습니다.
기본 FMBD의 CPU import 및 선형 실행은 이 선택적 런타임을 초기화하지 않습니다.
서로 다른 CUDA 런타임의 Torch/CuPy를 함께 사용하는 Windows 환경에서는 application이
컴파일러·DLL 환경을 명시적으로 준비해야 합니다. 백엔드가 전역 환경변수를 바꿔
의존성을 자동 설치하거나 다른 device로 옮기지는 않습니다.

## 사용자 내부력 모델 계약

내부력 provider는 다음 인터페이스를 사용합니다.

```python
class MyInternalForce:
    def validate_model(self, body_model):
        # 기저, 형상, 단위, dtype/device 등 이 모델이 필요한 조건을 확인합니다.
        ...

    def force_batch(self, q, *, displacement=None, positions=None):
        # q: (B, m). 반환: 같은 dtype/device의 (B, m) Torch tensor.
        # 반환값은 +에너지 gradient가 아니라 음의 복원력입니다.
        return -q - q**3  # 인터페이스 설명용. 실제 물성·좌표 단위와는 별도입니다.

    def restart_signature(self):
        return {"model": "my-internal-law", "version": 1, "parameters": {}}
```

`q`의 단위는 기저의 정규화에 의존합니다. 실제 modal force는 `q`에 켤레인
일반화 힘이며 각 성분을 곧바로 pN으로 해석하면 안 됩니다.
절점 위치는 nm, 절점 힘은 pN, 절점 모멘트·에너지는 pN nm, 시간은 ps입니다.

선택적 `displacement`는 몸체 기준 좌표계의 `(B,N,6)` 변형이고,
`positions`는 전체 pose를 적용하기 전 몸체 좌표계의 `(B,N,3)` 위치입니다.
이 값이 제공되지 않으면 provider가 `q`에서 필요한 형상을 복원해야 합니다.
내부 구성 관계가 몸체의 전역 병진·회전에 의존하도록 만들지 마세요.
평가 함수가 재료의 이력 상태를 진행하거나 난수를 소비해서도 안 됩니다.
midpoint는 같은 step에서 시험 형상을 평가하며 실패 시 몸체 좌표를 복원하지만,
provider가 변경한 이력까지 되돌리는 accepted-step 수명주기는 제공하지 않습니다.
손상·소성·hysteresis처럼 시간에 따라 진행하는 구성 모델은 현재 계약의 범위 밖입니다.

같은 provider 객체를 공유하고 같은 모델 조건에 속하는 몸체들은 한 번의
`force_batch` 호출로 평가할 수 있습니다. 몸체마다 똑같은 provider를 새로
만들면 이 공유와 배치 기회를 잃습니다. 서로 다른 물리 모델은 서로 다른
provider로 등록합니다.

에너지를 제공하려면 같은 입력을 받는 선택적 `energy_batch(...)`를 구현하고
몸체별 에너지 `(B,)`를 반환합니다. 에너지가 없으면 해당 비선형 strain energy는
진단 결과에서 생략합니다. 실제 힘과 다른 `0.5*q.T@K@q`를 비선형 에너지로
대신 기록하지 않습니다. 내부 에너지가 누락되면 로그는
`energy_pN_nm=nan`, `energy_complete=false`로 표시하고,
`reported_energy_pN_nm`에 실제 보고된 유한 항의 합을 따로 기록합니다.
`missing_internal_energy`는 내부 에너지가 없는 몸체를 식별합니다.
에너지 완전성 표시는 내부 에너지와 제공된 진단 에너지의 유효성에 대한 것으로,
모든 외부 힘이 보존적이거나 모든 `Interaction`의 에너지를 제공한다는 보장은 아닙니다.
`force_batch`가 기존 선형 항까지 포함한 전체 내부력을
반환하므로, 단순 보정항만 반환하면 기본 선형 항이 자동으로 더해지지 않습니다.

## 실제 FE 평가와 회전 투영

현재 기저를 \(\Phi\), 모드 좌표를 \(q\)라 하면 절점 변형은
\(u=\Phi q\)입니다. 병진 형상은 기준 좌표에 \(u_{\rm pos}\)를 더하고,
각 FE endpoint frame에는 \(\operatorname{Exp}([u_{\rm rot}]_\times)\)를 적용합니다.
비선형 beam/ss 구성 관계와 정전기 힘을 평가한 뒤 공간 모멘트를 모드 좌표에
켤레인 값으로 변환합니다.

\[
f_{\rm int}(q)=\Phi^T\operatorname{diag}(I,J_l(u_{\rm rot})^T)
              [f_{\rm FE}(q)-f_{\rm FE}(0)],\qquad
f_{\rm restoring}(q)=-f_{\rm int}(q).
\]

`f_FE(0)`는 기준 형상의 잔류 nodal force이며 **회전 pullback 전에** 뺍니다.
일반화 힘이 큰 수로 스케일될 수 있으므로 원점 오차나 유한차분 정확도는 적절한
thermal/물리 힘 규모로 정규화해 확인해야 합니다.
이 adapter는 공간 모멘트 잔류력 제거까지 포함한 전역 보존 에너지를 제공하지
않으므로 `energy_batch`를 구현하지 않습니다. 원래 FE 에너지나 `0.5*q.dot(force)`를
이 내부력의 일치하는 에너지로 대신 보고하지 않습니다.

이 경로는 동일한 affine 모드 기저와 기존 유한 절점 회전을 사용합니다.
rotation/strain graph, 비선형 manifold decoder, 새 모드 생성은 포함하지 않습니다.
내부 FE 모멘트의 위 Jacobian을 사용한다고 해서 기존 외부 `Interaction`의 모드
모멘트 투영까지 정확한 유한 내부 회전식으로 교체되는 것은 아닙니다.

## 고정 정전기 페어와 캐시

고정 페어는 백엔드 초기화 때 결정합니다. 명시적 `fixed_pairs`를 주거나,
`pair_cutoff_nm`로 기준 형상에서 한 번 선택할 수 있습니다. 기본값은 저장된
FE static reference의 활성 Soft-DH 페어입니다.

- 페어 목록을 고정해도 각 페어의 **현재 거리**, 원래 radial force switch와
  물리 cutoff는 평가합니다. 원래 힘 법칙의 특이성을 임의로 soften하지 않습니다.
- 새로 가까워진, 목록에 없는 페어를 온라인에서 찾거나 추가하지 않습니다.
  초기 목록이 이후 변형에서 필요한 접촉을 모두 포함한다는 보장은 없습니다.
- 이 페어는 한 몸체 **내부**의 ES입니다. 다른 몸체와의 DH·도킹·접촉은 기존
  `Interaction`에서 따로 정의하며 같은 항을 중복 등록하지 않아야 합니다.
- 기저·연결·물성·기준 형상·페어를 업로드해 공유합니다. 작업공간은 몸체 수와
  현재 Torch CUDA stream에 따라 캐시합니다. 현재 좌표의 힘을 이전 상태의 힘으로
  대체하는 캐시는 사용하지 않습니다.
- 같은 provider의 한 배치는 몸체별 FE topology를 offset해 모으고 beam force와
  모드 투영을 배치 처리합니다. 몸체 사이 새 FE 요소를 만드는 방식은 아닙니다.

입력이나 모델을 바꾸려면 해당 provider를 명시적으로 다시 구성해야 합니다.
등록한 비선형 모델에서 오류가 발생해도 선형 `-Kq`로 자동 전환하지 않습니다.
미등록 몸체의 기본 선형 경로와 오류 시 fallback은 서로 다른 동작입니다.

### 기하학 오류 검사와 캐시 수명

기본 `check_geometry=True`는 배치 호출 끝에서 GPU 오류 flag를 한 번 확인합니다.
유효하지 않은 요소 길이·frame·ES 페어 거리 또는 비유한 값이 있으면 예외를
발생시키며 계산을 선형 힘으로 바꾸지 않습니다. flag는 검사 후에도 유지됩니다.

고급 측정에서 `check_geometry=False`를 사용하면 호출마다 host 검사를 생략할 수
있지만, **step 또는 step 묶음을 수락·저장하기 전에** `law.check_errors()`를
호출해야 합니다. 오류가 있었다면 해당 시도 전체를 거절하고 마지막 유효 상태로
복구해야 합니다. `law.reset_errors()`는 오류를 확인하고 복구한 뒤 새 시도를
시작할 때만 사용합니다. 검사 전에 reset해서 오류 흔적을 지우면 안 됩니다.
반환된 힘은 새 Torch tensor이므로 다음 배치 호출의 작업공간 재사용으로
덮어쓰지 않습니다.

provider 구성 뒤 정적 입력이나 `BodyModel` tensor를 물리적으로 수정하는 사용은
지원하지 않습니다. 소스·기저·물성을 바꾸려면 새 provider를 구성하고 검증합니다.
GPU 작업공간은 재시작에 저장할 물리 상태가 아니며 필요할 때 재생성합니다.

## 이동도·잡음·적분 정책

내부 힘을 바꿔도 `BodyModel.mu`, `Bq`, 강체 `mu_rigid/S_rigid`를 재추정하지
않습니다. 기존 기준 형상에서 얻은 일정 이동도·잡음 모델을 사용합니다.
현재 FE adapter는 `n_respod_mode > 0`인 모델을 거절합니다. export에 residual
POD가 포함돼 있다면 위 예제처럼 제거한 NMA-only 모델을 구성해야 하며,
`internal_scheme="nma"`만 지정한다고 residual 기저가 제거되지는 않습니다.
큰 변형의 형상 의존 유체역학, 서로 다른 몸체 사이 hydrodynamic interaction,
강체–내부 모드 유체역학 결합을 새로 조립하는 기능은 아닙니다.

`IntegratorOptions`의 NMA/평균힘/OU 설정과 `DynamicsOptions`의 pose/modal
Brownian 설정은 application에서 명시합니다. 유한 온도 평균힘 보정이나 residual
OU와의 결합이 새 비선형 구성식에 대해 검증됐다고 가정하면 안 됩니다.
같은 seed가 같은 잡음을 제공하려면 몸체 등록 순서, 활성 채널, 적분 방식과 RNG
사용 순서도 같아야 합니다. 힘이 달라지면 같은 잡음을 써도 궤적은 달라집니다.

## 체크포인트와 비교 실행

선택적 provider의 `restart_signature()`는 JSON으로 표현할 수 있는 모델 식별과
파라미터를 반환해야 합니다. 체크포인트는 provider의 식별 및 공유 관계를
비교합니다. 사용자 지속 상태가 있다면 `state_dict()`/`load_state_dict()`를 함께
구현합니다. 함수 코드나 FE solver를 체크포인트에서 임의로 되살리지 않습니다.

서명이 없는 사용자 provider도 실행할 수 있지만 안전한 체크포인트 저장은
거절됩니다. native restart를 읽을 때는 같은 구성 모델을 먼저 등록해야 합니다.
비선형 등록이 없는 예전 체크포인트는 선형 구성으로 취급하며, 구성식 불일치를
우회해 조용히 다른 물리 모델로 이어 붙이지 않습니다.

선형 상태에서 비선형 구성을 비교하려면 다음처럼 **새 분기 실험**으로 구성합니다.
현재 8합체 준비·비교 절차는
[`compare_6hr_octamer.py`](../examples/compare_6hr_octamer.py)의
`prepare`, `linear`, `nonlinear` 모드를 참고하세요.

1. 원본 `q/R/c`와 필요한 결합·상호작용 기준 상태를 읽기 전용으로 복사합니다.
2. 서로 다른 새 출력 디렉토리에 선형/비선형 simulation을 구성합니다.
3. 내부 구성식 외 조건, 초기 상태·적분 간격·잡음 정책을 맞추고 변경 내용을 기록합니다.
4. 원본 checkpoint와 궤적을 덮어쓰거나 원래 조립 실행을 자동 재개하지 않습니다.

## 검증 결과를 해석하는 범위

단일 몸체 힘 평가, 다물체 force batch, 전체 `Simulation.step` 비용은 구분해서
보고합니다. 준비·JIT·출력 비용을 제외한 측정인지, interop과 오류 검사 비용을
포함하는지도 명시해야 합니다. 동일한 상태에서의 힘 비교와 동일 잡음의 실제
순차 적분은 서로 다른 검증입니다.

마지막 8합체에서 각 분기를 200 ns 진행하는 시험은 같은 초기 조립 구조의
단기 수치 실행 비교입니다. 비선형 분기가 실험 정답이거나 200 ns 후 평형에
도달했다는 증거, 장시간 안정성·정상분포·결합률 검증으로 해석하지 않습니다.
기존 `K_r`와 FE 원점 접선이 다른 경우 그 차이를 비선형 효과와 구분해야 합니다.


현재 8합체 예제는 원본 `q/R`를 보존하고, `c`에는 주기 이미지 정리와 하나의
공통 병진만 적용해 같은 상대 형상에서 두 분기를 시작합니다. 준비 결과와
원본 해시는 `manifest.json`에 기록합니다. 초기 점유 포트와 결합 topology를
고정하고, 초기 intrabody/interbody ES 페어 목록을 재사용하며 새 페어 탐색,
MC 전환이나 결합 재배정은 수행하지 않습니다. 나머지 용액 유닛을 생략한
독립 8합체 시험이므로 원래 전체 용액 조립 실행의 재개와 구분해야 합니다.
`quadratic_reference_energy_kBT`는 두 분기에 공통인 기준 강성의 진단 지표일 뿐,
비선형 분기의 실제 내부 에너지로 해석하지 않습니다.

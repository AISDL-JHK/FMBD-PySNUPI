# FMBD의 이론적 정식화

이 문서 모음은 FMBD-SNUPI의 유연 다물체 Brownian dynamics를 수학적으로 설명한다. 단일 물체의 평형 형상과 축소 모드는 PySNUPI에서 미리 계산하고, FMBD는 각 물체의 전체 이동·회전, 내부 모드, 물체 사이 상호작용을 시간에 따라 적분한다. 현재 기본 Torch runtime의 좌표, 힘, 확률 과정과 구현의 근사 범위를 함께 정리한다.

전체 계의 물체 수를 $B$라 하면 상태는

$$
\mathcal Q
=\left\{\left(\mathbf c_b,\mathbf R_b,\mathbf q_b,\mathbf z_b\right)\right\}_{b=1}^{B},
\qquad
\mathbf c_b\in\mathbb R^3,
\quad \mathbf R_b\in SO(3),
\quad \mathbf q_b\in\mathbb R^{m_b}
$$

이다. $\mathbf z_b$는 선택적인 residual POD(resPOD) 변동 좌표이며, closure가 없는 물체에는 존재하지 않는다. 구현에서는 각각 `BodyState.c`, `R`, `q`, `a`에 대응한다. $\mathbf a$를 노드 번호와 혼동하지 않도록 이 문서에서는 residual 좌표를 $\mathbf z$로 쓴다.

## 문서 구성

| 문서 | 내용 |
| --- | --- |
| [물체 모델과 모드 축소](model_and_reduction.md) | 기준 형상, NMA, 유한 회전 복원, 가상일에 따른 힘 투영, 선형 탄성, 고정된 유체역학 행렬과 축소의 한계. |
| [Brownian dynamics와 시간 적분](brownian_dynamics.md) | 강체·모드 잡음, fluctuation–dissipation 관계, 회전의 열적 drift, Euler 및 stochastic midpoint 적분, 선택적 평균힘·resPOD-OU closure. |
| [물체 사이 상호작용](interactions.md) | 노드 힘·모멘트, DH·Morse 쌍 포텐셜, ssDNA 연결자, 상호작용 힘의 조립. |
| [선택적 비선형 내부력](../nonlinear_internal_forces.md) | 고정 모드 기저에서 비선형 FE 힘을 조립·투영하는 CUDA 경로, 몸체별 구성 모델, 고정 정전기 페어와 검증 범위. |

처음 읽을 때는 물체 모델 → Brownian 적분 → 상호작용 순서가 적절하다. 실제 입력과 실행 예시는 [빠른 시작 안내](../quickstart_ko.md), FJC tether의 세부 사항은 [tether 문서](../fjc_tether.md), 재시작 파일과 이어달리기는 [restart 문서](../restart.md)를 참고한다.

## 단위와 부호

| 물리량 | 단위 또는 정의 |
| --- | --- |
| 위치, 병진 변위 | nm |
| 시간 | ps |
| 힘 | pN |
| 모멘트, 에너지 | pN nm |
| 회전 벡터 | rad |
| 온도 | K |
| 모드 좌표 | 선택한 기저의 정규화에 따라 결정됨 |

외적 행렬은 $[\mathbf v]_\times\mathbf w=\mathbf v\times\mathbf w$로 정의한다. 전체 물체 회전은 물체 좌표계의 회전 증분을 오른쪽에서 곱하여 갱신한다.

$$
\mathbf R^+=\mathbf R\operatorname{Exp}([\Delta\boldsymbol\theta_{\mathrm B}]_\times).
$$

여기서 아래첨자 $\mathrm B$는 물체 좌표계, $\mathrm G$는 전역 좌표계를 뜻한다. `GeneralizedForce.translation`과 `rotation`은 전역 좌표계의 합력과 합모멘트이고, 적분기가 이를 물체 좌표계로 변환한다. 모드 힘은 $\delta\mathbf q$에 켤레인 축소 일반화 힘이다.

FMBD에서 적분하는 힘은 물리적 힘이다. 내부 선형 탄성 에너지와 복원력의 부호는

$$
E_{\mathrm{el}}(\mathbf q)=\frac12\mathbf q^{\mathsf T}\mathbf K\mathbf q,
\qquad
\mathbf g_{\mathrm{el}}=-\nabla_{\mathbf q}E_{\mathrm{el}}=-\mathbf K\mathbf q
$$

이다. PySNUPI의 정적 평형 문서는 에너지 기울기를 내부력으로 부르는 경우가 있으므로, 두 문서를 연결할 때 이 음의 부호를 확인해야 한다.

## 모델이 표현하는 범위

물체 전체의 회전 $\mathbf R$은 유한 회전으로 표현하므로 큰 전역 회전이 가능하다. 기본 내부 구성 관계는 기준 평형 주변의 고정된 모드와 선형 강성으로 근사한다. 따라서 전역 회전이 크다는 사실과 내부 큰 변형을 정확히 표현한다는 주장은 서로 독립적이다. 모드를 늘려도 선형 구성 관계의 근사 자체가 없어지지는 않는다.

선택적 `Simulation(..., internal_force_model={"body_id": provider})`는 등록한 몸체의
`-Kq`를 provider의 내부 복원력으로 교체한다. `PySNUPIFixedPairInternalForce`는
실제 비선형 FE 힘을 조립하고 고정 모드 공간에 투영한다. 시간 적분법
`scheme="euler_brownian"` / `"midpoint_brownian"`과 구성 모델 선택은 독립적이며,
현재 FE 경로는 `internal_scheme="nma"`와 residual POD가 없는 모델을 사용한다.
고정된 이동도·잡음과 모드 기저는 유지되므로 이 선택만으로 큰 변형의 모든
근사가 해소되지는 않는다. [비선형 내부력 안내](../nonlinear_internal_forces.md)를 참고한다.

유체역학은 각 물체의 기준 형상에서 계산한 물체 좌표계 행렬을 사용한다. 한 물체의 $6\times6$ 강체 mobility 안에 있는 병진–회전 결합은 유지한다. 현재 runtime은 강체–내부 모드의 유체역학적 결합과 서로 다른 물체 사이의 유체역학적 상호작용을 자동으로 조립하지 않는다. 물체 사이의 포텐셜·연결자 힘과 유체를 통한 속도 결합은 별개의 항이다.

유한 회전 형상 복원과 내부 모드의 모멘트 투영도 구분해야 한다. 기본 외부 `Interaction`의 노드 모멘트 투영은 작은 내부 회전을 가정한다. 선택적 FE 내부력은 자체 회전 Jacobian을 사용하지만 외부 힘의 투영까지 교체하지 않는다. [가상일과 정확한 회전 Jacobian](model_and_reduction.md#4-가상일과-일반화-힘)에서 기본 투영의 정확한 식과 현재 계산식을 나란히 설명한다.

## 구현과 전처리의 경계

`BodyModel`은 기준 좌표, 모드, 강성, 마찰·mobility·잡음 인자 등 고정 데이터를 보관한다. `BodyState`는 시간에 따라 변하는 상태이다. 같은 `BodyModel`을 여러 물체가 공유할 수 있다.

한 단계의 계산은 형상 복원, 내부 복원력과 상호작용 힘의 평가, 노드 힘의 일반화 힘 투영, 확률적 상태 갱신으로 구성된다. 기본 midpoint 적분은 중간 상태에서도 형상과 힘을 다시 평가한다. 물체와 연결자의 batching은 같은 수식을 묶어 계산하는 실행 방식이다.

관련 구현은 [물체 모델](../../src/FMBD/core/body.py), [형상 복원](../../src/FMBD/core/reconstruction.py), [힘 투영](../../src/FMBD/core/projection.py), [탄성](../../src/FMBD/core/elasticity.py), [적분기](../../src/FMBD/dynamics/overdamped.py), [시뮬레이션 조립](../../src/FMBD/simulation.py)이다. PySNUPI 쪽 이론은 [모드 기반 선형 ROM](https://github.com/AISDL-JHK/PySNUPI/blob/main/docs/theory/linear_rom.md)과 [공통 유한 회전 역학](https://github.com/AISDL-JHK/PySNUPI/blob/main/docs/theory/common.md)에 정리되어 있다.


## MC/FMBD 자기조립

클러스터 이동도, MC/FMBD 공통 물리시계, 보존 퍼텐셜 계약과 도킹 후
relaxation의 가정은 [자기조립 모듈 가이드](../assembly.md)를 참고하세요.

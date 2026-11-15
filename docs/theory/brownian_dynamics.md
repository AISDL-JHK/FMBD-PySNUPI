# 강체와 축소 모드의 Brownian 동역학

이 문서는 현재 Torch 실행 경로의 수학적 모델과 갱신식을 설명한다.
기하와 일반화 힘의 정의는 [모델과 모드 축소](model_and_reduction.md)를 참고한다.
시간 단위는 ps, 길이는 nm, 힘은 pN, 에너지는 pN nm, 회전각은 rad이다.
아래의 모빌리티는 각 바디에 고정된 좌표계에서 정의한다.

## 1. 강체의 6차원 모빌리티

몸체에서 공간으로의 회전을 $\mathbf R$, 몸체 원점의 공간 위치를
$\mathbf c$라고 한다. 공간 좌표계의 합력과 원점 기준 토크가
$\mathbf F,\boldsymbol\tau$이면 몸체 좌표계의 wrench는

$$
\mathbf W_b=
\begin{bmatrix}
\mathbf R^T\mathbf F\\
\mathbf R^T\boldsymbol\tau
\end{bmatrix}.
$$

결정론적 병진 속도와 각속도는 다음과 같다.

$$
\begin{bmatrix}\mathbf u_b\\\boldsymbol\omega_b\end{bmatrix}
=\boldsymbol\mu_6\mathbf W_b,
\qquad
\boldsymbol\mu_6=
\begin{bmatrix}
\boldsymbol\mu_{tt}&\boldsymbol\mu_{tr}\\
\boldsymbol\mu_{rt}&\boldsymbol\mu_{rr}
\end{bmatrix},
\qquad
\boldsymbol\mu_{rt}=\boldsymbol\mu_{tr}^T.
$$

전체 $6\times6$ 행렬의 대칭성은 $3\times3$ 교차 블록
$\boldsymbol\mu_{tr}$ 자체의 대칭성을 뜻하지 않는다.
교차 블록은 토크에 의한 병진과 힘에 의한 회전을 나타낸다.

입력의 저항 행렬 $\mathbf Z_6$에 대한 이상적인 관계는
$\boldsymbol\mu_6=\mathbf Z_6^{-1}$이다. 실행 시에는 준비된
`mu_rigid`와 `S_rigid`를 사용한다.

## 2. 노이즈와 fluctuation-dissipation 관계

현재 코드의 실제 강체 노이즈 계수를 다음처럼 정의한다.

$$
\mathbf B_6=\boldsymbol\mu_6\mathbf S_6
=\begin{bmatrix}\mathbf B_t\\\mathbf B_r\end{bmatrix},
\qquad
\mathbf D_6=\frac12\mathbf B_6\mathbf B_6^T.
$$

열평형 입력에서는

$$
\mathbf S_6\mathbf S_6^T=2k_BT\mathbf Z_6,
\qquad
\mathbf D_6=k_BT\boldsymbol\mu_6.
$$

같은 Wiener 증분을 병진과 회전에 사용한다.

$$
\Delta\boldsymbol\eta=\mathbf B_6\Delta\mathbf W,
\qquad
\Delta\mathbf W\sim\mathcal N(\mathbf0,h\mathbf I_6),
\qquad
\operatorname{Cov}(\Delta\boldsymbol\eta)=2h\mathbf D_6.
$$

병진과 회전을 서로 독립인 난수로 바꾸면 교차 공분산이 사라지므로
동일한 모빌리티 모델이 아니다. 이하 보정은 실제 $\mathbf B_6$에서 계산한다.
입력 노이즈가 위 열평형 관계를 만족하는지도 별도로 충족되어야 한다.

## 3. 임의 기준점에서의 병진 열적 드리프트

### 3.1 왜 추가 항이 생기는가

몸체 좌표계의 모빌리티가 상수여도 공간 좌표계에서는 회전
$\mathbf R$에 따라 노이즈 방향이 변한다. 병진과 회전이 상관되어 있으면
그 결합에서 병진의 Itô 드리프트가 발생한다. 이는 외력이나 임의의
밀착 보정력이 아니라 강체 확산의 좌표 표현에서 나오는 항이다.

열적 노이즈의 $k$번째 열을 $\mathbf b_{t,k},\mathbf b_{r,k}$라고 할 때,
몸체 좌표계의 병진 보정은

$$
\boxed{
\mathbf w=\frac12\sum_{k=1}^{6}
\mathbf b_{r,k}\times\mathbf b_{t,k}.}
$$

Levi-Civita 기호를 사용하면

$$
w_i=\frac12\epsilon_{ijk}
\sum_{\ell=1}^{6}(B_r)_{j\ell}(B_t)_{k\ell}
=\epsilon_{ijk}(D_{rt})_{jk}.
$$

$\mathbf C=\mathbf D_{tr}=\tfrac12\mathbf B_t\mathbf B_r^T$로 두면
실제 사용하는 명시적 벡터는

$$
\boxed{
\mathbf w=
\begin{bmatrix}
C_{32}-C_{23}\\
C_{13}-C_{31}\\
C_{21}-C_{12}
\end{bmatrix}.}
$$

$\mathbf w$의 단위는 nm/ps이다. 공간 좌표계의 보정은
$\mathbf R\mathbf w$이며, 방향이 회전하므로 고정된 공간 방향으로의
일정한 표류를 뜻하지 않는다.

### 3.2 연속 시간 표현

고정된 몸체 모빌리티와 독립적인 바디별 유체 저항을 가정하면,
병진의 Itô 식은

$$
d\mathbf c
=\mathbf R\left[
\left(\boldsymbol\mu_6\mathbf W_b\right)_{1:3}
+\mathbf w\right]dt
+\mathbf R\mathbf B_t\,d\mathbf W.
$$

회전행렬에 대한 동등한 Itô 표현은

$$
d\mathbf R
=\mathbf R[\boldsymbol\omega_b]_\times dt
+\sum_k\mathbf R[\mathbf b_{r,k}]_\times dW_k
+\mathbf R\left(\mathbf D_{rr}
-\operatorname{tr}(\mathbf D_{rr})\mathbf I_3\right)dt.
$$

여기서 $[\mathbf a]_\times\mathbf b=\mathbf a\times\mathbf b$이다.
현재 회전 갱신은 지수맵을 사용하므로 마지막 회전 곡률 항을 작은 시간
간격에서 이미 생성한다. 병진 보정과 같은 방식으로 각도 벡터에
추가적인 상수 항을 더하지 않는다.

### 3.3 질량중심과 이동도 중심

자유 유체의 강체에는 교차 블록이 대칭이 되는 **이동도 중심**이 존재한다.
그 점에서는 $\mathbf C=\mathbf C^T$이므로 $\mathbf w=\mathbf0$이다.
교차 블록 자체가 0일 필요는 없다. 질량중심은 질량 분포로 결정되므로
일반적으로 이동도 중심과 일치하지 않는다.

기존 원점에서 이동도 중심으로의 몸체 벡터를 $\mathbf a$라 하면

$$
\left(\operatorname{tr}(\mathbf D_{rr})\mathbf I_3
-\mathbf D_{rr}\right)\mathbf a=\mathbf w.
$$

원점을 바꿀 때는 기하와 모빌리티를 함께 변환한다.

$$
\mathbf c'=\mathbf c+\mathbf R\mathbf a,
\qquad \mathbf X_i'=\mathbf X_i-\mathbf a,
\qquad
\mathbf T=
\begin{bmatrix}\mathbf I_3&-[\mathbf a]_\times\\
\mathbf0&\mathbf I_3\end{bmatrix},
$$

$$
\boldsymbol\mu_6'=\mathbf T\boldsymbol\mu_6\mathbf T^T,
\qquad \mathbf B_6'=\mathbf T\mathbf B_6,
\qquad \mathbf W_b'=\mathbf T^{-T}\mathbf W_b.
$$

메타데이터 `rigid_reference_center`만 바꾸는 것으로 이 변환을 대신할 수 없다.
현재 보정은 입력 기하의 원점을 유지한 채 적용한다. 벽이나 바디 사이의
유체역학적 상호작용으로 모빌리티 자체가 변하는 모델에는 추가적인
configuration-dependent drift가 필요하다. 그 효과는 현재 고정 모빌리티
모델에 포함되어 있지 않다.

## 4. 내부 모드의 overdamped 식

기본 선형 구성 모델에서 축소 좌표를 $\mathbf q$, 모드 강성을 $\mathbf K$, 모드 저항을
$\boldsymbol\Gamma$라고 하면

$$
U_{\mathrm{el}}=\frac12\mathbf q^T\mathbf K\mathbf q,
\qquad
\boldsymbol\mu_q=\boldsymbol\Gamma^{-1},
$$

$$
d\mathbf q
=\boldsymbol\mu_q
\left(-\mathbf K\mathbf q+\mathbf f_q^{\mathrm{interaction}}
+\mathbf f_q^{\mathrm{pre}}\right)dt
+\mathbf B_q\,d\mathbf W_q,
\qquad
\mathbf B_q\mathbf B_q^T=2k_BT\boldsymbol\mu_q.
$$

`internal_scheme="nma"`에서는 $\mathbf f_q^{\mathrm{pre}}=\mathbf0$이다.
`modal_mean_force`와 `meanforce_respod_ou`에서는 준비된 상수
`modal_mean_force`를 더한다. 상수 보정을 사용할 때 대응 에너지는
$\tfrac12\mathbf q^T\mathbf K\mathbf q
-\mathbf q^T\mathbf f_q^{\mathrm{pre}}$이다. 기본 strain 로그는
이 선형 보정항을 포함하지 않은 이차 에너지를 기록한다.

### 선택적 비선형 FE 내부력과 적분법 선택

`Simulation(..., internal_force_model={"body_id": provider})`를 사용하면 등록한
몸체의 $-\mathbf K\mathbf q$만 provider가 반환하는 내부 복원력
$\mathbf f_q^{\mathrm{internal}}(\mathbf q)$로 교체한다. 미등록 몸체는 기본 선형
구성 모델을 유지한다. 선택적 `PySNUPIFixedPairInternalForce`는 현재 변형에서
비선형 FE 힘을 조립하고 기존 모드 공간에 투영한다. 현재 FE 경로는
`internal_scheme="nma"`와 residual POD가 없는 모델을 사용하며, 내부 이동도와
잡음 인자 $\boldsymbol\mu_q,\mathbf B_q$는 기존 값을 유지한다.

시간 적분법은 별도로 `IntegratorOptions(scheme="euler_brownian")` 또는
`scheme="midpoint_brownian"`으로 선택한다. 비선형 투영은 새로운 시간 적분법이나
별도의 `scheme` 값이 아니다. `Simulation`을 통한 midpoint 실행은 중간 형상에서도
등록한 provider의 힘을 다시 평가하고, Euler는 현재 형상의 힘으로 갱신한다.
실제 FE adapter는 일치하는 내부 에너지를 제공하지 않으므로, 위의 이차 에너지를
비선형 strain energy로 기록하지 않는다. 고정 정전기 페어, 회전 pullback,
선택적 의존성과 재시작 조건은 [비선형 내부력 안내](../nonlinear_internal_forces.md)를 참고한다.

현재 실행은 강체와 내부 모드의 유체역학적 교차 블록을 사용하지 않는다.
두 채널은 각자의 노이즈를 가지며, 상호작용과 형상 재구성으로 결합된다.
내부 모드 이동도는 고정 행렬이므로 위의 원점 의존 강체 병진 보정을
모드 좌표에 그대로 추가하지 않는다.

## 5. Euler Brownian 갱신

$h=\Delta t$와 현재 상태의 힘을 사용한다.

$$
\boldsymbol\eta_n
=h\boldsymbol\mu_6\mathbf W_{b,n}
+\sqrt h\,\mathbf B_6\boldsymbol\xi_n,
\qquad \boldsymbol\xi_n\sim\mathcal N(\mathbf0,\mathbf I_6).
$$

$$
\boxed{
\begin{aligned}
\mathbf c_{n+1}&=\mathbf c_n+
\mathbf R_n\left((\boldsymbol\eta_n)_{1:3}+h\mathbf w\right),\\
\mathbf R_{n+1}&=\mathbf R_n
\operatorname{Exp}([\, (\boldsymbol\eta_n)_{4:6}\,]_\times),\\
\mathbf q_{n+1}&=\mathbf q_n+h\boldsymbol\mu_q\mathbf f_{q,n}
+\sqrt h\,\mathbf B_q\boldsymbol\zeta_n.
\end{aligned}}
$$

회전을 오른쪽에서 합성하므로 각도 증분은 몸체 좌표계의 양이다.

## 6. 현재 midpoint Brownian 갱신

기본 적분기는 중간 형상에서 힘을 재평가한다. 서로 독립적인 두 반스텝
노이즈를

$$
\boldsymbol\eta^a=\sqrt{h/2}\,\mathbf B_6\boldsymbol\xi^a,
\qquad
\boldsymbol\eta^b=\sqrt{h/2}\,\mathbf B_6\boldsymbol\xi^b
$$

로 생성한다. 모드 노이즈 $\boldsymbol\chi^a,\boldsymbol\chi^b$도
같은 방식으로 $\mathbf B_q$에서 생성한다.

### 예측 상태

$$
\boldsymbol\eta^p=\frac h2\boldsymbol\mu_6\mathbf W_{b,n}
+\boldsymbol\eta^a,
$$

$$
\begin{aligned}
\mathbf c_p&=\mathbf c_n+
\mathbf R_n\left((\boldsymbol\eta^p)_{1:3}+\frac h2\mathbf w\right),\\
\mathbf R_p&=\mathbf R_n
\operatorname{Exp}([\, (\boldsymbol\eta^p)_{4:6}\,]_\times),\\
\mathbf q_p&=\mathbf q_n+\frac h2\boldsymbol\mu_q\mathbf f_{q,n}
+\boldsymbol\chi^a.
\end{aligned}
$$

이 상태를 재구성한 후 모든 상호작용을 다시 평가하여
$\mathbf W_{b,p}$와 $\mathbf f_{q,p}$를 구한다. 공간 wrench를 몸체로
변환할 때에는 예측 회전 $\mathbf R_p$를 사용한다.

### 최종 상태

$$
\boldsymbol\eta^f=h\boldsymbol\mu_6\mathbf W_{b,p}
+\boldsymbol\eta^a+\boldsymbol\eta^b,
$$

$$
\begin{aligned}
\mathbf c_{n+1}&=\mathbf c_n+
\mathbf R_n\left((\boldsymbol\eta^f)_{1:3}+h\mathbf w\right),\\
\mathbf R_{n+1}&=\mathbf R_n
\operatorname{Exp}([\, (\boldsymbol\eta^f)_{4:6}\,]_\times),\\
\mathbf q_{n+1}&=\mathbf q_n+h\boldsymbol\mu_q\mathbf f_{q,p}
+\boldsymbol\chi^a+\boldsymbol\chi^b.
\end{aligned}
$$

최종 갱신은 예측 상태에 다시 더하는 것이 아니라 저장된
$(\mathbf c_n,\mathbf R_n,\mathbf q_n)$에서 시작한다. 따라서 반스텝과
전체 스텝의 드리프트가 중복 누적되지 않는다. 또한
$\operatorname{Cov}(\boldsymbol\eta^a+\boldsymbol\eta^b)=h\mathbf B_6\mathbf B_6^T$이다.

이 구현의 midpoint는 **중간 상태의 힘 재평가**를 뜻한다.
일반적인 위치 의존 다체 모빌리티에 대한 Fixman 적분기나 모든
곱셈 노이즈를 자동으로 처리하는 알고리즘과 동일시하지 않는다.
임의 원점의 강체 병진 보정은 위 식에 명시적으로 포함한다.

## 7. 잔여 POD / OU closure

잔여 좌표 $z_j$(`BodyState.a`)는 준비된 자기상관 계수 $\rho_j$와 평형 표준편차
$\sigma_j$로 업데이트한다.

$$
z_{j,n+1}=\rho_j z_{j,n}
+\sigma_j\sqrt{1-\rho_j^2}\,\xi_{j,n}.
$$

midpoint 예측과 최종 단계에서는 $\sqrt{\rho_j}$ 및 그에 대응하는
반스텝 innovation을 사용한다. `modal_brownian=False`이면 innovation은
0이고 감쇠만 적용한다. 준비된 `closure_dt_ps`와 적분 시간 간격은
동일해야 한다. 잔여 closure는 전체 비선형 내부 힘 모델을 대신하지 않는다.

## 8. 실행과 해석 범위

- `pose_brownian=False`이면 강체 노이즈와 $\mathbf w$를 함께 끈다.
  힘과 토크에 의한 결정론적 강체 이동은 계속 계산한다.
- 고정 바디는 갱신하지 않지만 다른 바디와의 상호작용에는 참여한다.
- 드리프트는 모델의 실제 노이즈에서 계산하고 장치 안에 캐시한다.
  모빌리티 또는 노이즈 텐서의 교체와 일반적인 in-place 변경 시 갱신한다.
  변경 카운터가 없는 inference tensor에서는 캐시 대신 다시 계산한다.
- CPU/CUDA 및 단일/배치 경로가 동일한 식을 사용한다. 난수 채널과
  기존 draw 순서는 이 보정으로 바뀌지 않는다.
- 구형 물체의 중심이나 이동도 중심에서도 회전 확산 자체는 남는다. 없어지는
  것은 이 절에서 유도한 병진 항이며, 모든 확률적 기하 효과가 아니다.
- `max_*_step` 제한은 큰 증분을 잘라 수치적으로 제한하므로 사용 시
  원래 확산 통계를 바꾼다. 기본값은 제한하지 않는다.
- 기본 midpoint도 임의로 큰 시간 간격에서 정확하거나 무조건 안정한
  방법은 아니다. 선형 내부 복원력의 Euler 안정성은
  $h\lambda_{\max}(\boldsymbol\mu_q\mathbf K)<2$를 요구하며,
  상호작용이 강하거나 기하가 빠르게 변하면 추가적인 시간 해상도가 필요하다.
- 이동도 중심을 사용하는 대칭 교차 블록에서는 병진 보정이 0이다.
  지수맵이나 대칭적인 강체 retraction이 이 보정을 이미 생성하는 다른
  적분기를 추가할 경우, 위의 명시적 항을 함께 넣어 중복 계산하지 않는다.

이 수정 이전에 저장된 상태는 같은 $(\mathbf c,\mathbf R,\mathbf q)$로
읽을 수 있다. 새 실행은 보정된 동역학으로 이어지므로 이전 버전의
확률 궤적과 seed가 같다는 이유로 좌표까지 동일하지는 않다.
모델/재시작 파일에 별도의 드리프트 배열을 저장할 필요는 없다.

## 9. 구현 위치

| 내용 | 코드 |
|---|---|
| 노이즈 기반 $\mathbf w$와 캐시 | [`BodyModel.rigid_thermal_drift`](../../src/FMBD/core/body.py) |
| Euler / midpoint 및 Brownian 선택 | [`dynamics/overdamped.py`](../../src/FMBD/dynamics/overdamped.py) |
| 바디별 마스크와 배치 갱신 | [`dynamics/_batched.py`](../../src/FMBD/dynamics/_batched.py) |
| 몸체별 내부 구성 모델과 비선형 FE 투영 | [`Simulation.evaluate_forces`](../../src/FMBD/simulation.py), [비선형 내부력 안내](../nonlinear_internal_forces.md) |
| 회전 지수맵 | [`math/so3.py`](../../src/FMBD/math/so3.py) |
| 재시작과 출력 | [재시작 문서](../restart.md), [`Simulation`](../../src/FMBD/simulation.py) |

## 참고 문헌

1. Delong, Balboa Usabiaga and Donev, **Brownian dynamics of confined rigid
   bodies**, J. Chem. Phys. 143, 144107 (2015).
   [DOI](https://doi.org/10.1063/1.4932062),
   [저자 원고](https://arxiv.org/abs/1506.08868).
   전체 강체 모빌리티, 기준점 변환, 이동도 중심 및 열적 드리프트의 근거다.
2. Bou-Rabee, Donev and Vanden-Eijnden, **Metropolis integration schemes for
   self-adjoint diffusions**.
   [저자 원고](https://arxiv.org/abs/1309.5037).
   모빌리티, fluctuation-dissipation 및 드리프트의 일관성을 다룬다.
   현재 FMBD 적분기가 해당 논문의 Metropolis 적분기라는 뜻은 아니다.

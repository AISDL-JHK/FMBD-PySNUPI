# FMBD 이론 학습 노트: 축소 Brownian 동역학에서 비선형 FE 투영까지

기준: **2026-11-16, FMBD `964f0d5`**. 현재 Torch runtime과 PySNUPI 전처리를
대조한 학습용 문서이다. 일반적인 지배방정식을 먼저 유도하고, 그중 현재 코드가
채택한 근사와 구현식을 따로 표시한다. 본문과 표의 짧은 기호는 일반 문자로 쓰고,
렌더링이 필요한 수식은 모두 독립된 블록으로 표시한다. 실제 용액 조립에서 이 동역학을 언제
사용하는지는 짝 문서 [어셈블리 이론 학습 노트](assembly_theory_ko.md)를 참고한다.

## 읽는 순서와 학습 목표

1. **1–3절:** 열잡음이 포함된 전체 운동방정식을 축소 좌표의 식으로 만든다.
2. **4–6절:** 강체 pose와 내부 변형을 분리하고, 힘·토크·잡음을 연결한다.
3. **7절:** NMA가 놓친 변동을 residual POD와 OU로 근사하는 과정을 이해한다.
4. **8–9절:** 시간 적분법과 선형/비선형 내부력 모델을 구별한다.
5. **10–12절:** 코드 선택, 검증 지표, 연습문제로 실제 사용까지 연결한다.

핵심 질문은 “노드 수를 줄였는가?”보다 **어떤 변형 공간에서, 어떤 힘과
이동도·잡음으로, 어떤 확률 과정을 적분하는가?**이다.

목차: [기호](#1-기호와-단위) · [전체 식](#2-전체-자유도의-운동방정식)
· [축소 유도](#3-축소-좌표의-brownian-지배방정식-유도)
· [형상·힘](#4-강체-pose와-내부-변형-형상과-힘의-유도)
· [유체역학](#5-강체와-내부-모드의-유체역학)
· [최종 SDE](#6-현재-fmbd가-적분하는-지배방정식)
· [POD–OU](#7-nma-residual-pod-ou)
· [적분](#8-시간-적분-euler와-현재의-midpoint)
· [비선형](#9-선형-rom과-비선형-fe-조립투영)
· [API](#10-수식과-api를-연결하기)
· [검증](#11-결과를-검증하는-순서)
· [연습](#12-복습-문제와-짧은-해설) · [근거](#13-구현-근거와-추가-읽기).

## 1. 기호와 단위

벡터는 열벡터이다. 외적 행렬은 다음 관계로 정의한다.

$$
[\mathbf a]_\times\mathbf b=\mathbf a\times\mathbf b
$$

아래첨자 B는 물체 좌표계, G는 전역 좌표계이다. 질량 행렬과 이동도를
혼동하지 않도록 질량은 M, 노드 이동도는 ℳ로 쓴다.

| 기호 | 의미와 크기 | 단위·주의 |
| --- | --- | --- |
| N, m, p | 노드 수, NMA 모드 수, residual POD 모드 수 | 보통 m, p ≪ 6N |
| u | 노드별 병진·회전 변형을 쌓은 6N 벡터 | 순서 `[x,y,z,rx,ry,rz]` |
| X_a, Q_a0 | 기준 노드 위치·방향 | nm, SO(3) |
| c, R | 물체 원점의 전역 위치·물체→전역 회전 | nm, SO(3) |
| Φ, q | NMA 기저 6N × m, 모드 좌표 m | q의 단위는 기저 정규화에 의존 |
| Ψ, z | residual POD 기저 6N × p, 계수 p | 코드의 `respod_psi`, `BodyState.a` |
| M, K₀ | 전체 질량·관성, 기준 접선강성 | 병진·회전 블록의 단위가 다름 |
| Γ₀, ℳ₀ | 전체 노드 저항·이동도 | ℳ₀ = Γ₀⁻¹ |
| K, Γ_q, μ_q | 축소 강성·저항·이동도 | μ_q = Γ_q⁻¹ |
| Z₆, μ₆ | 강체의 6 × 6 저항·이동도 | 병진–회전 교차 블록 포함 |
| F, τ, f_q | 전역 합력·합모멘트·모드 일반화 힘 | pN, pN nm, q에 켤레인 단위 |
| B_q, B₆ | 좌표 증분에 직접 곱하는 잡음 인자 | 공분산은 BBᵀ dt |
| W_t | 표준 Wiener 과정 | dW ∼ N(0, dt I) |
| h, k_B, T | 시간 간격, Boltzmann 상수, 절대온도 | ps, k_B = 0.01380649 pN nm/K, K |

예를 들어 300 K에서의 열에너지는 다음과 같다.

$$
k_BT\simeq4.142\,\mathrm{pN\,nm}.
$$

pN nm는 에너지이며,
`q`나 모드 힘의 각 성분을 각각 nm와 pN이라고 일괄 해석하면 안 된다.

## 2. 전체 자유도의 운동방정식

### 2.1 관성·점성·보존력·열잡음

우선 작은 변형을 표현하는 평탄한 좌표 u와 일정한 행렬을 생각한다.
운동량 평형과 선형 점성 저항으로부터 underdamped Langevin 식을 쓴다.

$$
\mathbf M\ddot{\mathbf u}
=-\nabla_{\mathbf u}U(\mathbf u)
-\boldsymbol\Gamma_0\dot{\mathbf u}
+\mathbf f_{\rm ext}+\boldsymbol\xi(t).
$$

결정론적 점성 소산률은

$$
\dot{\mathbf u}^T\boldsymbol\Gamma_0\dot{\mathbf u}\ge0
$$

이다.
열평형을 유지하려면 소산과 잡음을 독립적으로 고르면 안 된다.
대칭 양의 정부호 저항에 대한 fluctuation–dissipation 관계는

$$
\langle\boldsymbol\xi(t)\rangle=0,\qquad
\langle\boldsymbol\xi(t)\boldsymbol\xi(s)^T\rangle
=2k_BT\boldsymbol\Gamma_0\delta(t-s)
$$

이다. 즉 강하게 감쇠시키는 자유도에는 그에 대응하는 열적 힘이 필요하다.
백색잡음 힘 자체를 유한한 매 순간의 힘으로 해석하기보다는, 다음의
적분 관계와 공분산 조건으로 해석한다.

$$
\boldsymbol\xi(t)dt=\mathbf S_0d\mathbf W,\qquad
\mathbf S_0\mathbf S_0^T=2k_BT\boldsymbol\Gamma_0.
$$

### 2.2 Overdamped 극한

관성 완화시간이 관심 시간보다 충분히 짧다면 운동량을 빠른 변수로 제거한다.
일정한 저항·평탄한 좌표에서는

$$
\boldsymbol\Gamma_0\,d\mathbf u
=\big[-\nabla U+\mathbf f_{\rm ext}\big]dt+\mathbf S_0d\mathbf W,
$$

따라서

$$
\boxed{
d\mathbf u=\boldsymbol{\mathcal M}_0
\big[-\nabla U+\mathbf f_{\rm ext}\big]dt+\mathbf B_0d\mathbf W,
\quad
\mathbf B_0\mathbf B_0^T=2k_BT\boldsymbol{\mathcal M}_0.}
$$

여기서

$$
\mathbf B_0=\boldsymbol{\mathcal M}_0\mathbf S_0
$$

이다.
FMBD runtime은 관성 진동을 풀고 있는 것이 아니라 이 overdamped 종류의
동역학을 적분한다. NMA 전처리에 질량과 ω²가 쓰인다는 사실과 구별한다.

### 2.3 Fokker–Planck로 잡음 크기 확인하기

외력이 보존적이고 이동도가 상수이면 확률밀도 P(u, t)는

$$
\partial_tP
=\nabla\cdot\left[
\boldsymbol{\mathcal M}_0(\nabla U)P
+k_BT\boldsymbol{\mathcal M}_0\nabla P\right]
$$

를 따른다.

$$
P_{\rm eq}\propto e^{-U/k_BT}
$$

를 대입하면

$$
\nabla P_{\rm eq}=-(\nabla U)P_{\rm eq}/k_BT
$$

이므로 확률 전류가 0이다.
이것이 보존력·저항·잡음의 조합이 Boltzmann 분포와 일치하는 간단한 확인이다.

일반적인 **Euclidean 좌표의 위치 의존 이동도**에서는 Itô 식이

$$
d u_i=\left[-\mathcal M_{ij}\partial_jU
+k_BT\partial_j\mathcal M_{ij}\right]dt+B_{ik}dW_k
$$

형태의 열적 drift를 요구한다. 비선형 좌표·회전 다양체에는 좌표 측도도 함께
고려해야 한다. 위 평탄한 식을 모든 회전 좌표에 그대로 붙이면 안 된다.
현재 FMBD는 일반적인 형상 의존 다체 이동도를 조립하는 모델이 아니다.

## 3. 축소 좌표의 Brownian 지배방정식 유도

### 3.1 NMA 기저와 상태 근사

기준 평형에서는 에너지 기울기가 0이고, 그 주변의 에너지를 이차식으로 근사한다.

$$
\nabla U(0)=0,\qquad
U\simeq U_0+\tfrac12\mathbf u^T\mathbf K_0\mathbf u.
$$

자유 물체의 강체 6방향을 제외한 고유치 문제는

$$
\mathbf K_0\boldsymbol\phi_i
=\lambda_i\mathbf M\boldsymbol\phi_i,\qquad
\boldsymbol\Phi^T\mathbf M\boldsymbol\Phi=\mathbf I,
\qquad \mathbf u\simeq\boldsymbol\Phi\mathbf q
$$

이다. 기저를 저주파 순으로 잘라도 관심 하중의 모든 변형이 보존되는 것은 아니다.
기저 밖의 국소 접촉 변형은 모드 수를 늘리거나 기저를 바꾸어 검증해야 한다.

### 3.2 가상일로 힘을 투영하기

상태 근사를 미분하면

$$
\delta\mathbf u=\boldsymbol\Phi\delta\mathbf q
$$

이다.

$$
\delta W=\mathbf f^T\delta\mathbf u
=\mathbf f^T\boldsymbol\Phi\delta\mathbf q
=\underbrace{(\boldsymbol\Phi^T\mathbf f)}_{\mathbf f_q}^T\delta\mathbf q.
$$

따라서 일반화 힘은

$$
\mathbf f_q=\boldsymbol\Phi^T\mathbf f
$$

이다.
“힘을 줄인다”는 것은 임의의 평균이 아니라 **같은 가상일을 만드는 힘**을 구하는 일이다.
선형 에너지도 같은 방식으로

$$
U_r=\frac12\mathbf q^T\mathbf K\mathbf q,\qquad
\mathbf K=\boldsymbol\Phi^T\mathbf K_0\boldsymbol\Phi,\qquad
\mathbf f_q^{\rm int}=-\mathbf K\mathbf q
$$

가 된다. 이상적인 질량 정규화 NMA에서는

$$
\mathbf K=\operatorname{diag}(\lambda_i)
$$

이다.

### 3.3 저항을 투영한 뒤 역행렬을 취하는 이유

근사 속도는

$$
\dot{\mathbf u}=\boldsymbol\Phi\dot{\mathbf q}
$$

이므로
Rayleigh 소산함수는

$$
\mathcal R=\frac12\dot{\mathbf u}^T\boldsymbol\Gamma_0\dot{\mathbf u}
=\frac12\dot{\mathbf q}^T
\underbrace{(\boldsymbol\Phi^T\boldsymbol\Gamma_0\boldsymbol\Phi)}_{\boldsymbol\Gamma_q}
\dot{\mathbf q}.
$$

또는 전체 관성 식의 왼쪽에 Φᵀ를 곱하면

$$
\underbrace{\boldsymbol\Phi^T\mathbf M\boldsymbol\Phi}_{\mathbf I}\ddot{\mathbf q}
+\boldsymbol\Gamma_q\dot{\mathbf q}+\mathbf K\mathbf q
=\mathbf f_q^{\rm ext}+\boldsymbol\Phi^T\boldsymbol\xi.
$$

축소된 운동량도 제거하면

$$
\boxed{\boldsymbol\mu_q=(\boldsymbol\Phi^T\boldsymbol\Gamma_0\boldsymbol\Phi)^{-1}.}
$$

이는 일반적으로 ΦᵀΓ₀⁻¹Φ와 다르다.
예를 들어

$$
\boldsymbol\Gamma_0=\operatorname{diag}(1,4)
$$

,

$$
\boldsymbol\Phi=(1,1)^T/\sqrt2
$$

이면 두 값은 각각 0.4와 0.625이다.
선택한 부분공간에 속도를 제한한 저항 문제와, 전체 속도를 계산한 뒤 사영하는
문제의 물리 조건이 다르기 때문이다. 현재 exporter는 전자를 사용한다.

### 3.4 잡음도 같은 투영으로 유도하기

축소 확률 힘의 공분산은

$$
\begin{aligned}
\langle(\boldsymbol\Phi^T\boldsymbol\xi(t))
(\boldsymbol\Phi^T\boldsymbol\xi(s))^T\rangle
&=2k_BT\boldsymbol\Phi^T\boldsymbol\Gamma_0\boldsymbol\Phi\,\delta(t-s)\\
&=2k_BT\boldsymbol\Gamma_q\delta(t-s).
\end{aligned}
$$

따라서

$$
\mathbf S_q\mathbf S_q^T=2k_BT\boldsymbol\Gamma_q
$$

,

$$
\mathbf B_q=\boldsymbol\mu_q\mathbf S_q
$$

로 만들면

$$
\boxed{
d\mathbf q=\boldsymbol\mu_q[-\mathbf K\mathbf q+\mathbf f_q^{\rm ext}]dt
+\mathbf B_qd\mathbf W_q,\qquad
\mathbf B_q\mathbf B_q^T=2k_BT\boldsymbol\mu_q.}
$$

이 식이 기본 **축소 차원 Brownian 지배방정식**이다.
질량 정규화 때문에 K가 대각이어도 Γ_q와
μ_q는 대각일 필요가 없다. NMA 진동수와 overdamped 완화율은 다르다.

### 3.5 선형 모델의 완화시간과 평형 공분산

$$
\mathbf A=\boldsymbol\mu_q\mathbf K
$$

라 두면 무하중 평균은

$$
d\langle\mathbf q\rangle/dt=-\mathbf A\langle\mathbf q\rangle
$$

이다.
완화율은 A의 고유치이고, 대표 시간은 그 역수이다.
A가 비대칭처럼 보여도 양의 정부호 μ_q, K이면

$$
\boldsymbol\mu_q^{1/2}\mathbf K\boldsymbol\mu_q^{1/2}
$$

와 닮음 관계를 가져
고유치는 양의 실수이다.

정상 공분산 C는 Lyapunov 식

$$
\mathbf A\mathbf C+\mathbf C\mathbf A^T
=\mathbf B_q\mathbf B_q^T
$$

을 만족한다.

$$
\mathbf C=k_BT\mathbf K^{-1}
$$

를 대입하면 양변이
2k_BTμ_q가 된다. 이 결과는 **선형 보존력·일정 이동도·올바른 FDT**에
대한 기준이며, 실제 상호작용계 전체에 무조건 적용하는 공식은 아니다.

## 4. 강체 pose와 내부 변형: 형상과 힘의 유도

### 4.1 형상 복원

전체 물체의 큰 회전은 내부 변형과 분리한다.

$$
\mathbf u=\boldsymbol\Phi\mathbf q+\boldsymbol\Psi\mathbf z,\quad
\mathbf y_a=\mathbf X_a+\mathbf u_{a,\rm pos},\quad
\mathbf x_a=\mathbf c+\mathbf R\mathbf y_a,
$$

$$
\mathbf Q_a=\mathbf R\operatorname{Exp}([\boldsymbol\theta_a]_\times)\mathbf Q_{a0},
\qquad \boldsymbol\theta_a=\mathbf u_{a,\rm rot}.
$$

이 구조가 수천 번의 전체 회전과 작은 내부 모드를 함께 표현하게 한다.
회전행렬이 정확히 SO(3)에 속한다고 내부 탄성까지 자동으로 비선형이 되는 것은 아니다.

### 4.2 병진·회전·모드 일반화 힘

전역 노드 힘 f_a와 공간 미소 회전에 켤레인 모멘트 m_a에 대해

$$
\delta W=\sum_a\left(\mathbf f_a^T\delta\mathbf x_a
+\mathbf m_a^T\delta\boldsymbol\vartheta_{a,G}\right).
$$

노드의 현재 팔길이를 r_a = x_a − c라 하면, 전체 미소
회전 δϑ_G와 내부 변형에 대한 위치 변화는

$$
\delta\mathbf x_a=\delta\mathbf c
+\delta\boldsymbol\vartheta_G\times\mathbf r_a+\mathbf R\delta\mathbf y_a.
$$

$$
\mathbf f_a^T(\delta\boldsymbol\vartheta_G\times\mathbf r_a)
=(\mathbf r_a\times\mathbf f_a)^T\delta\boldsymbol\vartheta_G
$$

를 사용해
가상일을 δc, δϑ_G, δq의
계수별로 정리하면 강체 일반화 힘은

$$
\boxed{\mathbf F_G=\sum_a\mathbf f_a,\qquad
\boldsymbol\tau_G=\sum_a[(\mathbf x_a-\mathbf c)\times\mathbf f_a+\mathbf m_a].}
$$

관성 운동을 유지하는 역학에서는 이 힘이 운동량의 시간 변화와 같아진다.
예를 들어 질량중심의 선운동량과 각운동량 평형은 다음과 같다.

$$
\dot{\mathbf P}=\mathbf F_G,\qquad
\dot{\mathbf L}_{CM}=\boldsymbol\tau_{CM}.
$$

강체라면 물체 좌표계의
각운동량식은

$$
\mathbf I\dot{\boldsymbol\omega}
+\boldsymbol\omega\times\mathbf I\boldsymbol\omega=\boldsymbol\tau_B
$$

이다.
유연체의 완전한 관성식에는 내부 운동과의 결합도 필요하지만, 현재 runtime은
그 관성계를 풀지 않고 2절처럼 점성·힘·열잡음의 overdamped 균형을 사용한다.

토크의 팔길이는 현재 변형을 포함하고, 기준점은 c이다.
강체 적분에서는

$$
\mathbf W_B=[(\mathbf R^T\mathbf F_G)^T,
(\mathbf R^T\boldsymbol\tau_G)^T]^T
$$

로 바꾼다.

내부 모드의 병진 기여는

$$
\sum_a\boldsymbol\Phi_{{\rm pos},a}^T\mathbf R^T\mathbf f_a
$$

이다.
회전 벡터의 변화와 실제 공간 미소 회전은 유한 각도에서 서로 다르다.

$$
\delta\boldsymbol\vartheta_{a,G}
=\mathbf R\mathbf J_l(\boldsymbol\theta_a)
\boldsymbol\Phi_{{\rm rot},a}\delta\mathbf q,
$$

$$
\mathbf J_l(\boldsymbol\theta)=\mathbf I
+\frac{1-\cos\theta}{\theta^2}[\boldsymbol\theta]_\times
+\frac{\theta-\sin\theta}{\theta^3}[\boldsymbol\theta]_\times^2.
$$

따라서 정확한 chart pullback은

$$
\mathbf f_q^{\rm exact}
=\sum_a\left[
\boldsymbol\Phi_{{\rm pos},a}^T\mathbf R^T\mathbf f_a
+\boldsymbol\Phi_{{\rm rot},a}^T\mathbf J_l(\boldsymbol\theta_a)^T
\mathbf R^T\mathbf m_a\right].
$$

**현재 외부 `project_nodal_wrench`는 J_l ≈ I를 사용한다.**
노드 모멘트가 0이면 위 차이는 없지만, 유한 내부 회전의 모멘트가 있으면
일반적으로 정확한 에너지 기울기와 차이가 난다. 9절의 비선형 FE 내부력은
자체 Jacobian을 사용하며 이 외부 투영 API까지 바꾸지는 않는다.

## 5. 강체와 내부 모드의 유체역학

### 5.1 기준 형상의 RPY에서 두 이동도 얻기

PySNUPI는 기준 노드 형상의 generalized RPY 이동도
ℳ₀를 계산한다. 강체 속도 기저의 노드 블록은

$$
\mathbf H_a=\begin{bmatrix}\mathbf I&-[\mathbf X_a]_\times\\0&\mathbf I\end{bmatrix}.
$$

이를 쌓은 H로부터

$$
\mathbf Z_6=\mathbf H^T\boldsymbol\Gamma_0\mathbf H,\quad
\boldsymbol\mu_6=\mathbf Z_6^{-1},\quad
\boldsymbol\Gamma_q=\boldsymbol\Phi^T\boldsymbol\Gamma_0\boldsymbol\Phi
$$

를 얻는다. 실제 전처리는 Γ₀ 전체 역행렬을 저장하는 대신

$$
\boldsymbol{\mathcal M}_0\mathbf Y=[\boldsymbol\Phi,\mathbf H]
$$

를 풀어 투영한다.

### 5.2 어떤 결합을 유지하고 어떤 결합을 생략하는가

강체 이동도는

$$
\boldsymbol\mu_6=
\begin{bmatrix}\boldsymbol\mu_{tt}&\boldsymbol\mu_{tr}\\
\boldsymbol\mu_{rt}&\boldsymbol\mu_{rr}\end{bmatrix},\qquad
\boldsymbol\mu_{rt}=\boldsymbol\mu_{tr}^T
$$

전체를 사용한다. 반면 일반적인 강체–모드 공동 저항은

$$
\begin{bmatrix}\mathbf Z_6&\mathbf C_{rq}\\
\mathbf C_{rq}^T&\boldsymbol\Gamma_q\end{bmatrix},\qquad
\mathbf C_{rq}=\mathbf H^T\boldsymbol\Gamma_0\boldsymbol\Phi
$$

인데, 현재 FMBD는 C_rq를 생략하고 두 대각 블록을 각각 역산한다.
질량 내적에서 강체·내부 모드가 직교해도 유체 저항 내적에서 직교하는 것은 아니다.
또한 서로 다른 물체 사이의 hydrodynamic interaction이나 lubrication을
매 순간 조립하지 않는다. 물체 사이 포텐셜이 있다는 것과 유체를 통한 속도 결합은 별개이다.

**구현 범위:** 기준 형상의 이동도·잡음을 고정하고 전역 자세에 맞춰 회전한다.
내부 형상 변화에 따라 이동도를 재계산하는 nonlinear hydrodynamics는 아니다.

## 6. 현재 FMBD가 적분하는 지배방정식

### 6.1 병진–회전 잡음의 공분산

강체의 실제 잡음 인자는

$$
\mathbf B_6=\boldsymbol\mu_6\mathbf S_6
=\begin{bmatrix}\mathbf B_t\\\mathbf B_r\end{bmatrix},\quad
\mathbf S_6\mathbf S_6^T=2k_BT\mathbf Z_6,\quad
\mathbf D_6=\tfrac12\mathbf B_6\mathbf B_6^T=k_BT\boldsymbol\mu_6.
$$

동일한 6차원 Wiener 증분으로 병진과 회전을 만든다. 둘을 독립 난수로
바꾸면 μ_tr가 만드는 교차 확산이 사라진다.

### 6.2 임의 원점의 열적 병진 drift

물체 좌표계에서는 잡음이 상수여도 전역 잡음은 RB_t이다.
회전 잡음과 병진 잡음이 상관되어 있으면 Stratonovich→Itô 변환에서

$$
\boxed{\mathbf w=\frac12\sum_k\mathbf b_{r,k}\times\mathbf b_{t,k}}
$$

가 생긴다. 이는 방향 미분

$$
D_{\mathbf R\mathbf b_{r,k}}(\mathbf R\mathbf b_{t,k})
=\mathbf R(\mathbf b_{r,k}\times\mathbf b_{t,k})
$$

에서 나온다.

$$
\mathbf C_D=\tfrac12\mathbf B_t\mathbf B_r^T
$$

라 쓰면

$$
\mathbf w=(C_{D,32}-C_{D,23},\ C_{D,13}-C_{D,31},\ C_{D,21}-C_{D,12})^T.
$$

따라서 병진의 Itô 식은

$$
\boxed{d\mathbf c=\mathbf R\left[(\boldsymbol\mu_6\mathbf W_B)_t
+\mathbf w\right]dt+\mathbf R\mathbf B_t\,d\mathbf W_6.}
$$

회전은 Stratonovich 형식으로

$$
d\mathbf R=\mathbf R[\boldsymbol\omega_Bdt+\mathbf B_r\circ d\mathbf W_6]_\times
$$

,

$$
\boldsymbol\omega_B=(\boldsymbol\mu_6\mathbf W_B)_r
$$

라 쓸 수 있다.
동등한 회전행렬 Itô drift는

$$
\mathbf R(\mathbf D_{rr}-\operatorname{tr}\mathbf D_{rr}\mathbf I)dt
$$

이다.
지수맵 갱신은 작은 스텝에서 이 회전 곡률 효과를 생성하므로 각도에 같은
항을 별도로 상수처럼 더하지 않는다.

이동도 중심에서 C_D가 대칭이면 w = 0이다. 질량중심과
이동도 중심은 일반적으로 다르다. 원점을 바꾸려면 위치뿐 아니라 강체 이동도와
잡음·토크 기준도 함께 변환해야 한다. w는 자가추진 힘이 아니다.

### 6.3 내부 모드 식

각 물체는 독립적인 모드 Wiener 과정으로

$$
\boxed{d\mathbf q=\boldsymbol\mu_q
\left[\mathbf f_q^{\rm int}(\mathbf q)+\mathbf f_q^{\rm interaction}
+\mathbf r_{\rm pre}\right]dt+\mathbf B_qd\mathbf W_q}
$$

를 따른다. 기본 내부력은 −Kq이며, 평균힘 보정을 선택하지
않으면 r_pre = 0이다. 강체·모드 잡음의 교차 상관은 생략한다.
내부 상호작용은 형상과 힘을 통해 여러 물체를 연결하지만, 유체 이동도는
여전히 물체별로 분리되어 있다.

## 7. NMA, residual POD, OU

### 7.1 세 가지 역할을 구분하기

| 도구 | 선택하는 것 | 자동으로 해결하지 않는 것 |
| --- | --- | --- |
| NMA | 평형 접선강성의 저에너지 변형 방향 | 큰 변형의 비선형 구성 관계 |
| POD | 관측 snapshot의 큰 분산 방향 | 시간 상관과 응답 동역학 |
| OU | 계수의 정상 분산·지수 자기상관 | 비선형 force law, 일반적인 기억효과 |

현재 구현은 NMA를 버리고 POD로 대체하는 것이 아니라,
**NMA 좌표 + 상수 평균힘 + NMA 밖 residual POD의 독립 OU**를 결합한다.

### 7.2 Snapshot을 내부 좌표로 변환하기

전체 동역학 snapshot마다 질량 가중 강체 정렬로 전체 병진·회전을 제거한다.
노드 방향은 기준 방향에 대한 상대 회전의 SO(3) log로 바꾼다.
이렇게 얻은 열벡터를 s^(k) ∈ ℝ^(6N)라 하자.
강체 pose를 제거하지 않으면 POD가 내부 열적 변형 대신 전체 확산을 학습할 수 있다.

훈련 snapshot 수를 n_s, 평균을 s̄라 두고

$$
\mathbf Y=[\mathbf s^{(1)}-\bar{\mathbf s},\ldots,
\mathbf s^{(n_s)}-\bar{\mathbf s}],\quad
\mathbf Q=\boldsymbol\Phi^T\mathbf M\mathbf Y,\quad
\mathbf E=\mathbf Y-\boldsymbol\Phi\mathbf Q
$$

로 residual을 얻는다.

$$
\boldsymbol\Phi^T\mathbf M\boldsymbol\Phi=\mathbf I
$$

이면

$$
\boldsymbol\Phi^T\mathbf M\mathbf E=0
$$

이다.
POD의 내적은 **질량·관성 내적**이고 유체 저항 내적이 아니다.

### 7.3 질량 가중 snapshot POD

큰 6N × 6N 공분산 대신 snapshot 행렬의 Gram 문제를 푼다.

$$
\frac1{n_s-1}\mathbf E^T\mathbf M\mathbf E\,\mathbf v_j
=\nu_j\mathbf v_j,\qquad
\boldsymbol\psi_j=\frac{\mathbf E\mathbf v_j}{\sqrt{(n_s-1)\nu_j}}.
$$

그러면

$$
\boldsymbol\Psi^T\mathbf M\boldsymbol\Psi=\mathbf I
$$

이고

$$
\mathbf z^{(k)}=\boldsymbol\Psi^T\mathbf M\mathbf e^{(k)}
$$

이다.
큰 ν_j부터 선택하면 훈련 residual의 질량 가중 분산을 많이 보존한다.
그러나 분산이 작아도 결합부 국소 힘에 중요한 방향일 수 있다.

### 7.4 평균힘 보정

훈련 평균의 NMA 투영을

$$
\bar{\mathbf q}=\boldsymbol\Phi^T\mathbf M\bar{\mathbf s}
$$

라 하면

$$
\mathbf r_{\rm pre}=\mathbf K\bar{\mathbf q},\qquad
\mathbf f_q^{\rm int+pre}=-\mathbf K\mathbf q+\mathbf r_{\rm pre}
$$

로 평균을 옮긴다. 대응 에너지는

$$
U=\tfrac12\mathbf q^T\mathbf K\mathbf q-\mathbf r_{\rm pre}^T\mathbf q
$$

이고,
무하중 평균은 q̄이다. 이는 비선형 강성 조립이 아니다.
현재 학습은 평균의 NMA 투영을 보정하며, NMA 밖의 평균 변형 전체를 별도
정적 residual offset으로 자동 복원하는 절차는 아니다.

### 7.5 OU 식과 정확한 이산 전이

하나의 residual 계수를

$$
dz_j=-\frac{z_j}{\tau_j}dt
+\sqrt{\frac{2\sigma_j^2}{\tau_j}}dW_j
$$

로 근사하면 정상 분산은 σ_j², 자기상관은

$$
\langle z_j(t)z_j(0)\rangle=\sigma_j^2e^{-|t|/\tau_j}
$$

이다.
적분인자 exp(t/τ_j)를 곱해 한 간격 h를 정확히 적분하면

$$
\boxed{z_{j,n+1}=\rho_jz_{j,n}
+\sigma_j\sqrt{1-\rho_j^2}\,\xi_{j,n},\qquad
\rho_j=e^{-h/\tau_j}.}
$$

조건부 평균·분산은 각각 ρ_j z_j,n,
σ_j²(1 − ρ_j²)이다. 따라서 정상 분산은

$$
\rho_j^2\sigma_j^2+(1-\rho_j^2)\sigma_j^2=\sigma_j^2
$$

로 보존된다.
이 “정확함”은 **적합한 스칼라 OU 모형의 전이**에 대한 것이지 원래 FE 역학의 정확함이 아니다.

### 7.6 현재 fitting과 runtime의 제한

현재 전처리는 앞쪽 `train_fraction` 데이터만으로

$$
\widehat\rho_j=\frac{\sum_k z_{j,k+1}z_{j,k}}{\sum_k z_{j,k}^2},\qquad
\widehat\sigma_j^2=\operatorname{mean}_k(z_{j,k}^2)
$$

를 계산하고 ρ_j를 [0, 0.9999]로 제한한다. 음의 lag 상관이나 진동적
상관을 그대로 표현하지 않는다. ρ = 0은 매 스텝 기억을 잃는 이산 모형이며,
유한한 양의

$$
\tau=-h/\log\rho
$$

로 해석하는 경우와 구분한다.
POD 고유치의 n_s − 1 정규화와 표준편차의
표본수 정규화가 달라 유한 표본에서 σ_j² = ν_j가 정확한 항등식은 아니다.

runtime에서

$$
\mathbf u=\boldsymbol\Phi\mathbf q+\boldsymbol\Psi\mathbf z
$$

를
복원하므로 residual은 접촉 형상과 외력에 영향을 준다. 그러나 외력을
Ψ에 투영하여 z의 조건부 역학을 적분하지는 않는다.
독립 OU는 완전한 두 방향 역학 closure나 정확한 Mori–Zwanzig 기억 kernel이 아니다.
훈련하지 않은 큰 하중·큰 변형에서도 정확하다고 가정하면 안 된다.

runtime의 적분 간격은 export의 `closure_dt_ps`와 같아야 한다.
PySNUPI의 `OUClosure.at_time_step`은

$$
\rho(h')=\rho(h)^{h'/h}
$$

로 변환할 수 있지만,
현재 FMBD는 간격 불일치를 묵시적으로 재적합하지 않고 거절한다.
`modal_brownian=False`이면 OU innovation도 꺼지고 감쇠만 남는다.

## 8. 시간 적분: Euler와 현재의 midpoint

### 8.1 Euler–Maruyama의 모드 갱신

현재 총 모드 힘을 f_q,n이라 쓰면

$$
\mathbf q_{n+1}=\mathbf q_n+h\boldsymbol\mu_q\mathbf f_{q,n}
+\sqrt h\mathbf B_q\boldsymbol\zeta_n.
$$

강체는

$$
\boldsymbol\eta_n=h\boldsymbol\mu_6\mathbf W_{B,n}
+\sqrt h\mathbf B_6\boldsymbol\xi_n
$$

를 만들고

$$
\mathbf c_{n+1}=\mathbf c_n+\mathbf R_n[(\boldsymbol\eta_n)_t+h\mathbf w],\quad
\mathbf R_{n+1}=\mathbf R_n\operatorname{Exp}([ (\boldsymbol\eta_n)_r ]_\times)
$$

로 갱신한다. 같은 강체 난수 벡터에서 병진·회전 성분을 얻는다.

### 8.2 실제 midpoint는 두 반스텝 잡음을 사용한다

독립인 ζᵃ, ζᵇ로

$$
\boldsymbol\chi^{a,b}=\sqrt{h/2}\mathbf B_q\boldsymbol\zeta^{a,b}
$$

를 만든다.

$$
\mathbf q_p=\mathbf q_n+\frac h2\boldsymbol\mu_q\mathbf f_{q,n}+\boldsymbol\chi^a,
\qquad
\mathbf q_{n+1}=\mathbf q_n+h\boldsymbol\mu_q\mathbf f_{q,p}
+\boldsymbol\chi^a+\boldsymbol\chi^b.
$$

중간 형상에서 힘을 다시 평가한다. 최종 갱신은 예측 상태가 아니라 저장한
초기 상태에서 시작한다. 전체 잡음 공분산은

$$
\operatorname{Cov}(\boldsymbol\chi^a+\boldsymbol\chi^b)=h\mathbf B_q\mathbf B_q^T
$$

이다.

강체도

$$
\boldsymbol\eta^{a,b}=\sqrt{h/2}\mathbf B_6\boldsymbol\xi^{a,b}
$$

로
예측과 최종 증분을 만든다.

$$
\begin{aligned}
\boldsymbol\eta_p&=\tfrac h2\boldsymbol\mu_6\mathbf W_{B,n}+\boldsymbol\eta^a,\\
\mathbf c_p&=\mathbf c_n+\mathbf R_n[(\boldsymbol\eta_p)_t+\tfrac h2\mathbf w],\quad
\mathbf R_p=\mathbf R_n\operatorname{Exp}([ (\boldsymbol\eta_p)_r ]_\times),\\
\boldsymbol\eta_f&=h\boldsymbol\mu_6\mathbf W_{B,p}+\boldsymbol\eta^a+\boldsymbol\eta^b,\\
\mathbf c_{n+1}&=\mathbf c_n+\mathbf R_n[(\boldsymbol\eta_f)_t+h\mathbf w],\quad
\mathbf R_{n+1}=\mathbf R_n\operatorname{Exp}([ (\boldsymbol\eta_f)_r ]_\times).
\end{aligned}
$$

공간 wrench를 W_B,p로 변환할 때는 예측 회전 R_p를 쓰지만,
최종 pose는 초기 R_n, c_n에서 갱신한다. 외부 protocol의
환경값은 동일한 step context로 평가하며, 환경 시간까지 자동으로 t + h/2로 옮기는 절차는 아니다.

OU는

$$
\rho_{1/2}=\sqrt\rho
$$

, 반스텝 innovation
σ√(1 − ρ)를 사용해 두 번 갱신한다. 그 결과 총 감쇠는 ρ,
총 innovation 분산은 σ²(1 − ρ²)이다.

이 방법은 **명시적 중간 형상 force 재평가**이다. implicit midpoint,
정확한 선형 OU 전파, 일반적인 위치 의존 이동도의 Fixman 적분기와 동일하지 않다.
힘을 두 번 평가한다는 사실만으로 임의 곱셈 잡음의 drift가 해결되는 것도 아니다.

### 8.3 안정성과 평형 통계 오차

선형 무하중의 Euler 평균 증폭행렬은 I − hA이다.
양의 실수 완화율에 대해

$$
h\lambda_{\max}(\mathbf A)<2
$$

가 안정성 조건이다.
기저 강성 λ_i만 보고 시간을 정하면 이동도와 강한 외부 퍼텐셜을 놓친다.

스칼라 모드의 완화율, 확산계수, 완화시간을 다음과 같이 정의한다.

$$
a=\mu k,\qquad D=k_BT\mu,\qquad
\tau=1/a=1/(\mu k).
$$

따라서

$$
dq=-aqdt+\sqrt{2D}dW
$$

의 정확한 평형 분산은

$$
D/a=k_BT/k
$$

이고,
Euler의 안정성은

$$
|1-h/\tau|<1
$$

이다. Euler 정상 분산은

$$
\operatorname{Var}_h(q)=\frac{2Dh}{1-(1-ah)^2}
=\frac{D/a}{1-ah/2}
$$

이다. 즉 발산하지 않아도 정확한 D/a보다 분산을 크게 만들 수 있다.
현재 midpoint의 결정론적 증폭은 1 − ah + (ah)²/2이고, 음의 실축 안정구간이
무한히 넓어지지는 않는다. h, h/2, h/4의 관측량 수렴을 확인해야 한다.

일정한 선형 계에 대한 이론적 정확 전이는

$$
\mathbf q_{n+1}=e^{-\mathbf A h}\mathbf q_n+\boldsymbol\eta_h,\quad
\operatorname{Cov}\boldsymbol\eta_h
=\mathbf C-e^{-\mathbf A h}\mathbf C e^{-\mathbf A^Th}
$$

이지만, 현재 일반 FMBD 적분기의 선형 옵션이 이 matrix exponential을
사용하는 것은 아니다. residual OU의 정확한 갱신과 NMA 좌표의 명시적 갱신을 구분한다.

## 9. 선형 ROM과 비선형 FE 조립·투영

### 9.1 서로 독립인 두 선택 축

| 선택 축 | 현재 선택 | 의미 |
| --- | --- | --- |
| 시간 적분 | Euler / midpoint Brownian | 이미 주어진 힘으로 상태를 어떻게 전진시키는가 |
| 내부 구성 관계 | 선형 −Kq / 비선형 FE 투영 | 현재 상태에서 어떤 내부력을 계산하는가 |

따라서 “비선형 적분”이라고 말할 때는 비선형 힘을 Euler로 적분하는지,
midpoint로 적분하는지까지 구분해야 한다. 새 FE 경로는 새 시간 적분 scheme이 아니다.

### 9.2 실제 비선형 힘을 조립하는 순서

1. 같은 Φ로 u = Φq를 복원한다.
2. 현재 노드 위치와 Exp([u_rot]×)로 FE frame을 만든다.
3. 비선형 beam·ss 구성 관계 및 **초기화 때 정한 intrabody 정전기 pair**의 힘을 조립한다.
4. FE 모멘트를 회전 벡터에 켤레인 값으로 pullback하고 Φᵀ로 투영한다.
5. 기존 −Kq를 이 복원력으로 교체하고 외부 interaction의 힘을 더한다.

고정 pair란 힘을 초기 값으로 고정한다는 뜻이 아니다. 각 pair의 현재 거리와
원래 switch·cutoff는 계산하지만, 목록 밖의 새 접촉을 자동 탐색하지 않는다.

### 9.3 기준 잔류력과 부호

원래 FE assembler가 양의 내부 저항/에너지 gradient를
f_FE(q)로 반환한다고 하자. 현재 adapter는 기준 잔류력을
**회전 pullback 전에** 빼고 다음 식을 사용한다.

$$
\boxed{\mathbf f_q^{\rm restore}(\mathbf q)
=-\boldsymbol\Phi^T\operatorname{diag}(\mathbf I,\mathbf J_l^T)
\big[\mathbf f_{\rm FE}(\mathbf q)-\mathbf f_{\rm FE}(0)\big].}
$$

`force_batch`가 반환하는 것은 이 음의 복원력이다. 내부 구성 모델 전체를
반환해야 하므로 비선형 보정항만 반환하면 자동으로 −Kq가 추가되지 않는다.

기준 잔류력을 포함한 공간 모멘트를 먼저 빼는 관례는 일반적으로 하나의 전역
보존 chart 에너지의 gradient라고 보장되지 않는다. 따라서 현재 adapter는
일치하는 `energy_batch`를 제공하지 않는다. ½qᵀKq나
½qᵀf(q)를 실제 비선형 strain energy로 대신 보고하면 안 된다.

### 9.4 극복한 것과 남은 근사

비선형 FE 투영은 현재 변형의 구성 관계와 힘을 다시 평가하므로,
고정된 기준 접선강성만 사용하는 근사를 완화한다. 그러나 아래는 그대로 남는다.

- 변형 공간은 고정된 affine NMA 기저이며 기저 밖 변형을 새로 생성하지 않는다.
- 기준 형상의 이동도·잡음과 강체–모드/물체 사이 HI 생략은 유지된다.
- 내부 FE 모멘트의 Jacobian과 외부 interaction의 모멘트 투영은 별도이다.
- 고정 intrabody ES pair 영역 밖 접촉은 자동으로 추가되지 않는다.
- 현재 FE provider는 CUDA float64와 **residual POD가 없는** 모델을 요구한다.

같은 provider를 공유하는 동일 모델의 여러 몸체는 FE topology를 body offset으로
배치하여 한꺼번에 평가한다. 이는 독립 몸체 내부력을 묶는 계산 최적화이며
몸체 사이에 새 FE 요소를 생성하는 물리적 결합이 아니다.

## 10. 수식과 API를 연결하기

| 수학적 선택 | 코드 |
| --- | --- |
| 기본 선형 −Kq, 평균힘 없음 | `IntegratorOptions(internal_scheme="nma")` |
| 선형 −Kq + r_pre | `internal_scheme="modal_mean_force"` |
| 평균힘 + residual POD–OU | `internal_scheme="meanforce_respod_ou"` |
| 시간 적분 | `scheme="euler_brownian"` 또는 `"midpoint_brownian"` |
| 선택한 몸체의 비선형 내부력 | `Simulation(..., internal_force_model={body_id: law})` |
| 강체·모드 잡음 활성화 | `DynamicsOptions.pose_brownian`, `.modal_brownian` |
| 동일 수식의 body batching | `FMBDSystem(batch_bodies=True)`, `IntegratorOptions(batch_bodies=True)` |

FE 경로에서는 `internal_scheme="nma"`로 평균힘·OU 보정을 추가하지 않는다.
이 이름이 비선형 provider를 선형 힘으로 되돌리는 것은 아니다.
export에 residual POD가 있으면 다음처럼 **명시적으로 제거**해야 한다.

```python
from dataclasses import replace
import torch
from FMBD import BodyModel, IntegratorOptions, OverdampedFMBDIntegrator
from FMBD import PySNUPIFixedPairInternalForce, Simulation

model = replace(
    BodyModel.from_fmbd_data("FMBD_data.pkl", device="cuda:0", dtype=torch.float64),
    respod_psi=None, respod_ou_rho=None, respod_ou_sigma=None, closure_dt_ps=None,
)
law = PySNUPIFixedPairInternalForce("FMBD_data.pkl", "static_state.pysnupi.h5", device=0)
integrator = OverdampedFMBDIntegrator(
    5.0, IntegratorOptions(scheme="euler_brownian", internal_scheme="nma"),
    generator=torch.Generator(device="cuda:0").manual_seed(123),
)
# system에는 위 model로 만든 몸체a,b와 application의 상호작용을 등록한다.
simulation = Simulation(system, protocol, integrator,
                        internal_force_model={"a": law, "b": law})
```

이는 선택 구조를 보이는 코드 조각이다. `system`, `protocol`, 초기 비중첩 배치와
상호작용은 application에서 구성한다. 설치·검증·재시작 계약은
[비선형 API 문서](../nonlinear_internal_forces.md)에 정리되어 있다.
기본 runtime은 Torch CPU/CUDA를 쓰고, 선택적 FE 경로만 PySNUPI·CuPy·SciPy가 필요하다.

## 11. 결과를 검증하는 순서

### 11.1 서로 다른 오차를 한 숫자로 섞지 않기

| 오차 | 확인 방법 |
| --- | --- |
| 모드 절단 | 모드 수를 늘려 관심 형상·힘·접합부 지표 수렴 확인 |
| 구성 관계 | 같은 형상에서 선형 힘과 원래 FE 조립/비선형 투영 힘 비교 |
| 시간 이산화 | 같은 물리 조건의 h, h/2, h/4 통계 비교 |
| 유체역학 | 기준 이동도·형상 의존성·생략된 교차 결합의 영향 분리 |
| closure | 검증 구간의 평균·분산·상관시간·하중 응답 확인 |
| 표본 오차 | 여러 seed, 자기상관을 고려한 유효 표본 수와 신뢰구간 |

같은 seed는 같은 확률 과정 실현을 뜻하지 않을 수 있다. 몸체 순서·활성 난수
채널·Euler/midpoint·난수 묶음이 바뀌면 소비 순서도 달라진다.
공통 난수 비교가 성립해도 단일 궤적이 정확도나 평형의 증거는 아니다.

### 11.2 최소 검증 문제

1. 무힘 강체: Cov(Δη) = 2D₆h와 교차 블록을 확인한다.
2. 원점 이동: 위치·이동도·잡음을 함께 바꾸고 물리적으로 같은 확산을 얻는지 확인한다.
3. 무하중 선형 ROM: 평균 0, 공분산 k_BT K⁻¹, 완화율 μ_qK를 확인한다.
4. OU: 정상 분산 σ²와 lag 상관 ρ^k를 확인한다.
5. 비선형 FE: 같은 q에서 독립 원본 FE 조립과 배치 힘의 부호·크기를 비교한다.

잡음 인자에는 export 온도가 이미 들어 있다. 환경의 온도 이름만 바꾸어도
`Bq`나 `S_rigid`가 자동으로 다시 생성된다고 가정하지 않는다.
`max_*_step`으로 증분을 잘라내면 확산 통계가 달라지므로 수치 안정화의 물리적 영향을 따로 평가한다.

### 11.3 에너지 로그 해석

선형 strain은 ½qᵀKq이다. 평균힘을 쓰면 총 보존 에너지 해석에는
−r_preᵀq도 필요하다. 비선형 provider에 에너지가 없으면 해당 항은 누락되며,
현재 로그는 `energy_complete=false`, `energy_pN_nm=nan`으로 표시한다.
`reported_energy_pN_nm`는 제공된 유한 항의 합이지 전체 물리 에너지의 보증이 아니다.
여러 에너지나 함수 실행시간은 포함 관계를 확인하고 중복 합산하지 않는다.

## 12. 복습 문제와 짧은 해설

**문제 1.** 저항을 두 배로 키우면 결정론적 속도와 확산은 각각 어떻게 변하는가?

해설: 이동도는 절반, 같은 힘의 속도와 확산계수도 절반이다. 좌표 잡음의
표준편차 계수는 1/√2배다. 점성 힘 잡음의 크기와 좌표 잡음을 혼동하지 않는다.

**문제 2.** 질량 정규화 NMA에서 강성이 대각이면 모드 Brownian 운동도 독립인가?

해설: 일반적으로 아니다. Γ_q가 비대각이면 모드 속도와 잡음이 결합한다.
완화시간은 K 단독이 아니라 μ_qK로 결정된다.

**문제 3.** 한 스텝의 Brownian 증분을 두 반스텝으로 나눌 때 같은 난수를 두 번
단순히 더하면 왜 문제가 되는가?

해설: 두 독립 √(h/2) ξ의 합은 분산 h이지만, 동일 난수를 두 번 더하면
분산 2h가 된다. 현재 midpoint는 서로 독립인 두 half-noise를 사용한다.

**문제 4.** ρ = 0.9인 OU에서 ρz + σξ로 갱신하면 정상 분산은?

해설: σ²/(1 − 0.9²)로 목표 σ²보다 커진다. 올바른 innovation은
σ√(1 − ρ²) ξ이다.

**문제 5.** 비선형 FE 투영을 사용하면 모든 공간 자유도가 복원되는가?

해설: 아니다. 힘은 비선형 FE에서 계산하지만 상태는 계속 u = Φq에 제한된다.
기저 밖 형상, 새로운 접촉 pair, 형상 의존 이동도까지 자동으로 얻지는 않는다.

**문제 6.** 200 ns 동안 에너지 평균이 일정하면 평형에 도달했다고 할 수 있는가?

해설: 에너지보다 느린 굽힘·비틀림·계면 재배열이 남을 수 있다. 구조 지표와
상관시간·초기조건 의존성·여러 seed를 함께 확인해야 한다.

**문제 7.** 외력이 residual POD 형상을 바꾸는 경로를 현재 closure가 직접 적분하는가?

해설: 현재 OU는 하중을 받아 갱신되는 residual 힘 방정식이 아니다. residual이
접촉 형상에 영향을 주지만 역방향 피드백은 별도 closure 모델링 문제이다.

## 13. 구현 근거와 추가 읽기

### 13.1 이 문서와 코드를 함께 읽는 순서

| 읽을 대상 | 확인할 내용 |
| --- | --- |
| [모델과 모드 축소](../theory/model_and_reduction.md) | 기저, 가상일, 유체역학 투영의 상세 식 |
| [Brownian 기술 문서](../theory/brownian_dynamics.md) | 강체 drift와 실제 갱신 규약 |
| [비선형 FE 기술 문서](../nonlinear_internal_forces.md) | 잔류력·회전 pullback·고정 pair·에너지 한계 |
| [core/body.py](../../src/FMBD/core/body.py) | `BodyModel`의 실제 행렬과 잡음 기반 drift |
| [core/reconstruction.py](../../src/FMBD/core/reconstruction.py) | q, z, R, c에서 노드 형상 복원 |
| [core/projection.py](../../src/FMBD/core/projection.py) | 외부 노드 wrench의 모드·강체 투영 |
| [simulation.py](../../src/FMBD/simulation.py) | 선형/비선형 힘 선택과 midpoint force callback |
| [dynamics/overdamped.py](../../src/FMBD/dynamics/overdamped.py) | 단일 몸체 Euler·midpoint·OU |
| [dynamics/_batched.py](../../src/FMBD/dynamics/_batched.py) | 같은 식의 다물체 배치 갱신 |
| [constitutive/pysnupi.py](../../src/FMBD/constitutive/pysnupi.py) | 실제 FE 조립·투영 provider |
| [tests/test_constitutive.py](../../tests/test_constitutive.py) | 내부력 교체, 적분, 재시작 검증 |
| [tests/test_pysnupi_internal_cuda.py](../../tests/test_pysnupi_internal_cuda.py) | 원본 FE와 1·2·8몸체 배치 힘 비교 |

PySNUPI의 대응 전처리는
[modal.py](https://github.com/AISDL-JHK/PySNUPI/blob/main/pysnupi/rom/modal.py),
[hydrodynamics.py](https://github.com/AISDL-JHK/PySNUPI/blob/main/pysnupi/rom/hydrodynamics.py),
[closure.py](https://github.com/AISDL-JHK/PySNUPI/blob/main/pysnupi/rom/closure.py),
[fmbd.py](https://github.com/AISDL-JHK/PySNUPI/blob/main/pysnupi/rom/fmbd.py)이다.
소스의 `main`은 나중에 바뀔 수 있으므로 재현 연구에서는 artifact와 commit을 함께 기록한다.

### 13.2 원전에서 더 읽기

아래 문헌은 일반 이론의 근거이다. 이 패키지가 각 문헌의 알고리즘 전체를
그대로 구현했다는 뜻은 아니며, 실제 구현식은 앞 절과 연결된 소스가 기준이다.

1. Kubo (1966), *The fluctuation-dissipation theorem*, Reports on Progress in Physics 29, 255.
   [원문 DOI](https://doi.org/10.1088/0034-4885/29/1/306).
   2–3절의 열잡음·소산 관계를 더 공부할 때 읽는다.
2. Ermak & McCammon (1978), *Brownian dynamics with hydrodynamic interactions*,
   Journal of Chemical Physics 69, 1352. [원문 DOI](https://doi.org/10.1063/1.436761).
   이동도·확산 공분산·Brownian 시간 전진을 연결하는 고전 논문이다.
3. Uhlenbeck & Ornstein (1930), *On the Theory of the Brownian Motion*,
   Physical Review 36, 823. [원문 DOI](https://doi.org/10.1103/PhysRev.36.823).
   7절의 선형 확률 완화와 OU 과정을 이해하는 출발점이다.
4. Sirovich (1987), *Turbulence and the dynamics of coherent structures, Part I*,
   Quarterly of Applied Mathematics 45, 561–571. [원문 DOI](https://doi.org/10.1090/qam/910462).
   snapshot 기반 저차원 기저 구성의 원리와 연결된다. 현재 코드의 질량 내적과
   residual 제거는 위 구현 설명대로 따로 확인한다.
5. Delong, Balboa Usabiaga & Donev (2015), *Brownian dynamics of confined rigid bodies*,
   Journal of Chemical Physics 143, 144107.
   [원문 DOI](https://doi.org/10.1063/1.4932062), [저자 preprint](https://arxiv.org/abs/1506.08868).
   회전과 형상 의존 잡음의 drift를 이해하는 비교 자료이다. 현재 midpoint를
   이 논문의 Fixman/RFD 방법과 동일한 적분기라고 해석하지 않는다.

### 13.3 공부를 마친 뒤 스스로 설명할 수 있어야 할 것

- 왜 자유 물체의 강체 6모드를 내부 NMA 기저에서 제외하는가?
- 왜 mass metric과 friction metric이 서로 다른가?
- 왜 힘·잡음·이동도를 함께 투영해야 하는가?
- 왜 큰 전체 회전, 비선형 내부력, 큰 변형 기저, 형상 의존 유체역학은 다른 문제인가?
- 왜 residual POD의 공간 분산 보존과 OU의 시간 상관 근사는 별개의 검증인가?
- 왜 timestep 안정성, 통계 정확도, 열평형 도달은 서로 다른 판단인가?

어셈블리에서는 이 동역학을 모든 유닛에 계속 적용하지 않고, 거리와 접촉 상태에
따라 강체 확산·MC·FMBD를 선택한다. 그로 인한 시간·이동도·내부 유연성의 의미를
[어셈블리 이론 학습 노트](assembly_theory_ko.md)에서 이어서 다룬다.

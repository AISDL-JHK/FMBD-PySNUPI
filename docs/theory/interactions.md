# 상호작용, 절점 하중, 일반화 힘

이 문서는 활성 PyTorch 구현의 `src/FMBD/interaction/`,
`core/projection.py`, `core/elasticity.py`, `simulation.py`에 대응한다.
길이는 nm, 힘은 pN, 에너지와 모멘트는 pN nm, 시간은 ps를 사용한다.
아래 식의 벡터는 열벡터이며, 코드의 절점 배열은 벡터를 행으로 저장한다.
쌍 인덱스는 각 body 내부의 0부터 시작하는 절점 번호이다.

| 구현 | 입력과 출력 | 초기 배치가 정하는 것 |
|---|---|---|
| `DebyeHuckelInteraction` | body 사이 절점 쌍의 중심 반발력 | 이웃 목록의 기준 위치 |
| `SingleStrandBeamInteraction` | ssDNA 연결부의 힘과 양 끝 모멘트 | 연결부의 각도 기준 프레임 |
| `SingleStrandTetherInteraction` | FJC 근사에 의한 중심 인장력 | 절점 연결 관계 |
| `EulerBernoulliBeamInteraction` | 연결 보의 힘과 양 끝 모멘트 | 길이, 위치, 방향의 무변형 기준 |
| `CollectiveAxialTorsionInteraction` | body 회전 자유도에 직접 작용하는 토크 | body의 기준 자세와 고정 전역 축 |
| `MorsePairInteraction` | 지정한 절점 쌍의 중심력 | 절점 연결 관계 |
| `FunctionalInteraction` | 사용자 함수의 `InteractionResult` | 사용자 함수에서 정의 |

외력은 아래의 사용자 함수 인터페이스로 넣고, 점성 저항은 적분기의
이동도에 반영한다. 새로운 포텐셜은 같은 하중 인터페이스로 추가할 수 있다.

## 1. 힘을 합산하는 인터페이스

상호작용은 현재 재구성된 전역 절점 위치와 방향을 읽고
`InteractionResult`를 반환한다. `NodalWrench.force`, `NodalWrench.moment`는
각각 `(N, 3)`이며 전역 좌표계의 힘과 절점에 직접 가하는 모멘트이다.
모멘트는 위치에 작용하는 힘의 지레팔 모멘트와 구별한다.
`GeneralizedForce`는 병진 `(3,)`, 회전 `(3,)`, 모드 `(m,)`의 하중이다.

한 절점에 여러 연결부가 붙으면 `index_add_`로 기여를 더한다.
`Simulation.evaluate_forces`는 각 상호작용의 절점 하중을 먼저 합산한 뒤
body마다 투영한다. 직접 반환된 일반화 힘과 body 내부 탄성력도 더한다.

$$
\mathbf g_b
=\begin{bmatrix}\mathbf 0\\\mathbf 0\\-\mathbf K_b\mathbf q_b\end{bmatrix}
+\sum_\alpha \mathbf g_{b,\alpha}^{\mathrm{direct}}
+\mathcal P_b\!\left(\sum_\alpha\mathbf w_{b,\alpha}\right).
$$

`diagnostics=False`에서는 에너지를 계산하지 않는 상호작용이 있다.
`energy=None`은 상호작용이 없다는 뜻이 아니다. `energy`는 힘 계산의
입력도 아니며, 반환값의 존재만으로 힘과 에너지의 미분 일치를 보장하지
않는다. 특히 아래의 DH cutoff와 집단 비틀림 구현에는 그 구별이 필요하다.

## 2. 가상일과 일반화 힘의 투영

body의 중심 위치를 $\mathbf c$, 자세를 $\mathbf R\in SO(3)$,
모드 좌표를 $\mathbf q$라 하자. 절점 $i$의 병진·회전 모드 블록은
$\boldsymbol\Phi_i^x,\boldsymbol\Phi_i^\theta\in\mathbb R^{3\times m}$이다.
잔차 POD 좌표가 있는 경우 아래 $\mathbf y_i$에는 그 재구성 변위도 포함한다.

$$
\mathbf y_i=\mathbf X_i+\boldsymbol\Phi_i^x\mathbf q,
\qquad
\mathbf x_i=\mathbf c+\mathbf R\mathbf y_i,
\qquad
\boldsymbol\rho_i=\mathbf x_i-\mathbf c.
$$

코드가 사용하는 선형 회전 모드의 가상 운동은 다음과 같다.
여기서 $\delta\boldsymbol\alpha$는 전역 좌표계에서의 body 가상 회전이다.

$$
\delta\mathbf x_i
=\delta\mathbf c
+\delta\boldsymbol\alpha\times\boldsymbol\rho_i
+\mathbf R\boldsymbol\Phi_i^x\delta\mathbf q,
\qquad
\delta\boldsymbol\beta_i
\simeq\delta\boldsymbol\alpha
+\mathbf R\boldsymbol\Phi_i^\theta\delta\mathbf q.
$$

절점 힘 $\mathbf f_i$와 직접 모멘트 $\mathbf m_i$의 가상일을 정리하면
현재 `project_nodal_wrench`의 세 출력이 얻어진다.

$$
\begin{aligned}
\delta W
&=\sum_i\left(\mathbf f_i^T\delta\mathbf x_i
+\mathbf m_i^T\delta\boldsymbol\beta_i\right)\\
&=\mathbf F^T\delta\mathbf c
+\boldsymbol\tau^T\delta\boldsymbol\alpha
+\mathbf Q^T\delta\mathbf q,\\[2mm]
\mathbf F&=\sum_i\mathbf f_i,\\
\boldsymbol\tau&=\sum_i\left(\boldsymbol\rho_i\times\mathbf f_i+\mathbf m_i\right),\\
\mathbf Q&=\sum_i\left[
(\boldsymbol\Phi_i^x)^T\mathbf R^T\mathbf f_i
+(\boldsymbol\Phi_i^\theta)^T\mathbf R^T\mathbf m_i\right].
\end{aligned}
$$

따라서 회전 자유가 있는 tether도 body의 부착점이 중심에서 벗어나면
$\boldsymbol\rho_i\times\mathbf f_i$를 통해 body 토크를 만든다.
직접 절점 모멘트가 0이라는 조건과 body 토크가 0이라는 조건은 다르다.

텐서 형태에서는 $F,M,P\in\mathbb R^{N\times3}$를 각각 절점 힘,
절점 모멘트, `xrel` 배열로 두고, 두 `phi` 배열은 $(N,3,m)$로 둔다.

$$
F_a^{\mathrm{global}}=\sum_i F_{ia},\qquad
\tau_a=\sum_i\left(\epsilon_{abc}P_{ib}F_{ic}+M_{ia}\right),
\qquad
Q_k=\sum_{i,a}\left[
\Phi^x_{iak}(F R)_{ia}+\Phi^\theta_{iak}(M R)_{ia}\right].
$$

이것이 코드의 `force @ R`, `moment @ R` 및
`einsum("nim,ni->m", ...)`에 해당한다.
동일 크기 body의 배치 계산은 앞에 batch 축만 추가하고 같은 합과 곱을
수행한다. 배치가 물리적 연결을 추가하거나 자유도를 평균하지 않는다.

유한 회전에서의 범위도 명시해야 한다. 재구성은
$\mathbf Q_i=\mathbf R\operatorname{Exp}([\boldsymbol\theta_i]_\times)\mathbf Q_{0i}$,
$\boldsymbol\theta_i=\boldsymbol\Phi_i^\theta\mathbf q$를 사용한다.
이 지수좌표를 정확히 미분하면 모드에 의한 전역 가상 회전은
$\mathbf R\mathbf J_l(\boldsymbol\theta_i)
\boldsymbol\Phi_i^\theta\delta\mathbf q$이다.
현재 투영은 이 $\mathbf J_l$을 넣지 않는 선형 회전 모드 근사이다.
따라서 절점 모멘트가 있는 에너지의 모드 좌표 미분과 투영 결과가 임의의
큰 모드 회전에서도 정확히 같다고 해석하면 안 된다.
중심력만 반환하는 DH와 FJC tether에는 이 절점 모멘트 항이 없다.
잔차 POD 좌표는 기하에 참여하지만 이 투영에서 별도 일반화 힘을 받지
않고, 적분기의 지정된 확률 과정으로 갱신된다.

## 3. Debye–Hückel 절점 반발력

### 3.1 스크리닝과 단위

이 모델은 선형 스크리닝의 쌍 포텐셜을 사용한다.
원래 전해질 이론의 출처는
[Debye와 Hückel (1923), 원문](https://knowledge.electrochem.org/estir/hist/hist-12-Debye-1.pdf)이다.
현재 구현에서 유효 절점 전하 $q_e$는 기본 전하 $e$를 단위로 한 수치이며
기본값은 0.7이다. 서로 다른 전하의 곱 대신 모든 쌍에 $q_e^2$를 쓰므로
기준 구현은 같은 유효 전하를 가진 절점의 반발 모델이다.

일반적인 이온 강도 정의와 MgCl$_2$의 기본 변환은 다음과 같다.

$$
I=\frac12\sum_s c_s z_s^2,
\qquad
I_{\mathrm{MgCl_2}}=\frac12(4C+2C)=3C.
$$

`context.environment["Mg_mM"]`에서 $C$를 읽으며, `ionic_strength` 함수를
교체하면 다른 조성의 $I$를 제공할 수 있다. 코드의 단위 변환은
$I_{\mathrm{mol/nm^3}}=10^{-27}I_{\mathrm{mM}}$이다.
유전율과 열에너지의 수치는 아래와 같이 내부 단위로 바뀐다.

$$
\begin{aligned}
\epsilon_0^{*}
&=8.854187817\times10^{-12}
(6.24150934\times10^{18})^2\,10^{-30},\\
k_BT&=0.013806504\,T\quad[\mathrm{pN\,nm}],\\
\lambda_D
&=\sqrt{\frac{\epsilon_0^{*}\epsilon_r k_BT}
{2N_A I_{\mathrm{mol/nm^3}}}},
\qquad \kappa=\lambda_D^{-1},\\
A&=\frac{q_e^2}{4\pi\epsilon_0^{*}\epsilon_r}.
\end{aligned}
$$

기본 $T=300$ K, $\epsilon_r=80$이다. $I\le0$은 허용하지 않는다.
$q_e$는 상수 또는 현재 context를 받는 함수이며 매 힘 평가에서 갱신된다.

### 3.2 실제 힘, 거리 제한, cutoff

body A의 $i$와 body B의 $j$에 대해 반발 방향을 다음과 같이 정한다.

$$
\mathbf r_{ij}=\mathbf x_{Ai}-\mathbf x_{Bj},\quad
r_{ij}=\|\mathbf r_{ij}\|,\quad
\bar r_{ij}=\max(r_{ij},r_{\min}),\quad
\mathbf n_{ij}^{\epsilon}=\frac{\mathbf r_{ij}}{\max(r_{ij},10^{-12}\,\mathrm{nm})}.
$$

기본 $r_{\min}=0.2$ nm, $r_c=4\lambda_D$이다.
`apply_force_cutoff=True`이면 $\chi_{ij}=\mathbf1_{r_{ij}\le r_c}$이고,
꺼져 있으면 목록 안의 모든 쌍에 $\chi_{ij}=1$을 쓴다.

$$
\begin{aligned}
V(r)&=A\frac{e^{-\kappa r}}r,\\
f(r)&=-V'(r)
=A e^{-\kappa r}\left(\frac\kappa r+\frac1{r^2}\right),\\
\mathbf f_{Ai}^{(ij)}&=\chi_{ij}f(\bar r_{ij})\mathbf n_{ij}^{\epsilon},
\qquad
\mathbf f_{Bj}^{(ij)}=-\mathbf f_{Ai}^{(ij)}.
\end{aligned}
$$

힘의 크기는 $r_{\min}$ 아래에서 제한된다. $r=0$에서는 방향 벡터도
0이므로 코드의 힘은 0이다. 이 모델은 단단한 비관통 접촉 조건을
부과하지 않는다. 절점 모멘트는 0이고 중심 반발력만 절점에 합산한다.

### 3.3 현재 diagnostic energy와 힘을 적분한 에너지

이 절의 cutoff와 그에 따른 에너지 식은 기본 설정인
`apply_force_cutoff=True`를 기준으로 한다.

현재 코드가 `energy`로 기록하는 값은 다음 식이다.

$$
U_{\mathrm{diag}}=\sum_{(i,j)\in\mathcal N}
\chi_{ij}V(\bar r_{ij}).
$$

$r_{\min}<r<r_c$에서는 이 에너지의 미분이 위 힘과 일치한다.
그러나 $r<r_{\min}$에서 $U_{\mathrm{diag}}$는 상수인 반면 힘은 유한한
반발력을 유지하고, cutoff에서는 에너지가 0으로 불연속적으로 바뀐다.
따라서 이 diagnostic 합을 전역적으로 힘과 일치하는 포텐셜이라고
사용할 수 없다.

차이를 명확히 하기 위해 $r_c>r_{\min}$이고 방향의 $10^{-12}$ nm 제한을
무시할 수 있는 거리에서, 실제 제한된 힘을 적분한 연속 포텐셜은 다음과
같이 쓸 수 있다. **아래 $U_F$는 설명을 위한 식이며 현재 반환 에너지가 아니다.**

$$
U_F(r)=
\begin{cases}
V(r_{\min})-V(r_c)+f(r_{\min})(r_{\min}-r),&0<r<r_{\min},\\
V(r)-V(r_c),&r_{\min}\le r\le r_c,\\
0,&r>r_c.
\end{cases}
$$

$U_F$는 cutoff에서 연속이지만 그 기울기는 불연속이다.
현재 구현에는 force shift나 부드러운 switching 함수가 없다.

### 3.4 이웃 목록이 적용하는 범위

기본 목록 반경은 $r_{\mathrm{list}}=r_c+\texttt{skin}$이며
`skin=2.0` nm이다. 현재 기준 위치에서
$\|\mathbf x_{Ai}-\mathbf x_{Bj}\|\le r_{\mathrm{list}}$인 적격 쌍만 저장한다.
`excluded_nodes_a/b`는 지정 절점에 접하는 모든 쌍을 제거한다.

목록이 아직 없거나 목록 반경이 바뀌면 다시 만든다. 그 외에는 기본적으로
1000 step마다 다음 이동량을 확인하고 skin을 넘으면 다시 만든다.

$$
\max_i\|\mathbf x_{Ai}-\mathbf x_{Ai}^{\mathrm{ref}}\|
+\max_j\|\mathbf x_{Bj}-\mathbf x_{Bj}^{\mathrm{ref}}\|
>\texttt{skin}.
$$

반경 계산과 이동 검사 주기는 힘 법칙과 별개의 수치 선택이다.
검사 사이에 skin을 소진하면 필요한 쌍이 누락될 수 있으므로
`rebuild_check_every`는 변위 크기에 맞춰야 한다.
`freeze_neighbor_list=True`는 이동에 의한 재탐색을 끄며,
`initial_pair_cutoff`는 기본 목록 반경을 대체한다.
`apply_force_cutoff=False`도 저장되지 않은 모든 쌍을 복원하지 않는다.

## 4. ssDNA의 방향을 갖는 corotational beam

### 4.1 염기 수에서 재료 계수로

`SingleStrandDNAParameters.from_nucleotides(n)`의 $n$은 부착 염기를
제외한 unpaired nucleotide 수이다. 현재 코드의 보간식은 부착 염기 두 개를
더한 $N=n+2$로 계산한다. 아래 숫자는 현재 구현의 재료 규약이며,
새로운 ssDNA 조건에 대한 보편적인 실험 보정값으로 해석하지 않는다.

$$
\begin{aligned}
d&=e^{-0.20(N-3)},\\
L_c&=[0.38d+0.68(1-d)](N-1),\\
l_p&=5.4(L_c-0.38)e^{-0.21(L_c-0.38)}+0.67,\\
\eta&=2.5-0.75L_c/0.67,\\
L_0&=L_c\sqrt{\frac{\eta+\sqrt{\eta^2+14}}7},\\
EA_{\mathrm{low}}&=15,\qquad EA_{\mathrm{high}}=710,\\
s&=80\ln(0.072l_p+1.16),\\
EI&=k_B(300\,\mathrm K)l_p,\\
GJ&=2+13e^{-0.3(L_c-2\cdot0.38)}.
\end{aligned}
$$

$L_c,l_p,L_0$의 단위는 nm, $EA$는 pN, $EI,GJ$는 pN nm$^2$이다.
기본 $n=16$일 때 $L_c\simeq11.3061$ nm이다.
이 beam의 재료 온도는 생성식에 300 K로 들어가며, context 온도에 따라
자동으로 바뀌지 않는다.

### 4.2 길이에 따라 갱신하는 축력과 그 적분

현재 연결부 길이를 $L=\|\mathbf x_B-\mathbf x_A\|$라 하고
$\sigma(z)=(1+e^{-z})^{-1}$로 정의한다.

$$
EA(L)=EA_{\mathrm{low}}
+(EA_{\mathrm{high}}-EA_{\mathrm{low}})
\sigma\!\left[s\left(\frac L{L_c}-1\right)\right],
\qquad
T(L)=EA(L)\frac{L-L_0}{L_0}.
$$

$EA$는 초기 길이에서 고정하지 않고 매 평가의 현재 길이로 다시 계산한다.
$L>L_0$이면 인장, $L<L_0$이면 압축 축력이 된다.
이에 맞는 축 에너지는 다음의 적분이다.

$$
U_{\mathrm{ax}}(L)=\int_{L_0}^{L}EA(\ell)\frac{\ell-L_0}{L_0}\,d\ell,
\qquad
\frac{dU_{\mathrm{ax}}}{dL}=T(L).
$$

그러므로 힘에는 추가 $EA'(L)$ 항이 없다.
$\tfrac12 EA(L)(L-L_0)^2/L_0$를 에너지로 가정하면 그 미분은
$T(L)+\tfrac12EA'(L)(L-L_0)^2/L_0$가 되므로 현재 법칙과 달라진다.
접선 강성을 구할 때에는 $EA'$가 나타난다.

$$
T'(L)=\frac{EA(L)}{L_0}+\frac{L-L_0}{L_0}EA'(L),\qquad
EA'(L)=\frac{s(EA_{\mathrm{high}}-EA_{\mathrm{low}})}{L_c}
\sigma(1-\sigma).
$$

힘 계산은 위 $T(L)$를 직접 사용한다. diagnostic 에너지는 전이 구간을
나눈 뒤 구간별 32점 Gauss–Legendre 적분으로 $U_{\mathrm{ax}}$를 계산한다.
초기 부착점 간격은 $L_0$를 다시 정의하지 않으므로 초기 상태에도 축력이
있을 수 있다.

### 4.3 이동 프레임, 굽힘·비틀림 에너지, 절점 하중

초기 연결 방향을 첫 번째 축으로 하는 프레임을 만들고, 두 끝 절점의
초기 프레임에 상대적인 상수 행렬 $C_A,C_B$로 저장한다.
현재 절점 방향을 $Q_A,Q_B$라 하면
$H_A=Q_A C_A$, $H_B=Q_B C_B$이다.
다음 식에서 $[\mathbf v]_\times\mathbf u=\mathbf v\times\mathbf u$이며,
$\operatorname{Log}$는 회전행렬의 회전벡터이다.

$$
\begin{aligned}
\mathbf d&=\mathbf x_B-\mathbf x_A,\qquad
\mathbf n=\mathbf d/L,\\
H_m&=H_A\operatorname{Exp}\!\left(\tfrac12\operatorname{Log}(H_A^T H_B)\right),\\
\mathbf a&=H_m\mathbf e_1,\qquad
K=[\mathbf a\times\mathbf n]_\times,\\
P&=I+K+\frac{K^2}{1+\mathbf a^T\mathbf n},\qquad H=P H_m,\\
\mathbf r_A&=\operatorname{Log}(H^T H_A),\qquad
\mathbf r_B=\operatorname{Log}(H^T H_B).
\end{aligned}
$$

$P$는 midpoint 프레임의 축을 현재 chord에 맞추는 최소 회전이다.
코드는 분모를 $10^{-10}$ 이상으로 제한한다. 서로 반대인 축 부근의
기하학적 특이성을 그 제한이 물리적으로 해결하는 것은 아니다.
같은 절점 위치로 인해 $L=0$이 되는 경우도 이 beam의 유효 범위가 아니다.

$\mathbf r_A=(r_{A1},r_{A2},r_{A3})^T$에서 첫 성분이 비틀림이고
나머지가 굽힘이다. 에너지는 다음과 같다.

$$
\begin{aligned}
U&=U_{\mathrm{ax}}+U_{\mathrm{ang}},\\
U_{\mathrm{ang}}
&=\frac{GJ}{2L_0}(r_{A1}-r_{B1})^2
+\frac{2EI}{L_0}\sum_{k=2}^{3}
\left(r_{Ak}^2+r_{Bk}^2+r_{Ak}r_{Bk}\right).
\end{aligned}
$$

절점의 전역 가상 회전 $\delta\boldsymbol\alpha_A,
\delta\boldsymbol\alpha_B$는 $\delta H_A=[\delta\boldsymbol\alpha_A]_\times H_A$
처럼 왼쪽에서 작용한다. 각 연결부는 다음 아홉 가상 변수를 미분한다.

$$
\mathbf v=(d_1,d_2,d_3,\alpha_{A1},\alpha_{A2},\alpha_{A3},
\alpha_{B1},\alpha_{B2},\alpha_{B3}),\qquad
g_\ell=\frac{\partial U_{\mathrm{ang}}}{\partial v_\ell}.
$$

이때 코드가 합산하는 실제 절점 힘과 모멘트는 다음과 같다.

$$
\mathbf f_A=\mathbf g_{1:3}+T(L)\mathbf n,
\qquad \mathbf f_B=-\mathbf f_A,
\qquad
\mathbf m_A=-\mathbf g_{4:6},
\qquad \mathbf m_B=-\mathbf g_{7:9}.
$$

이는 $\delta\mathbf d=\delta\mathbf x_B-\delta\mathbf x_A$와
$\delta U=-\delta W$에서 정해지는 부호이다.
각도 미분에는 $\delta\mathbf r=J_l(\mathbf r)^{-1}
\operatorname{vee}(\delta Z Z^T)$ 등의 $SO(3)$ 미분을 명시적으로
전파한다. 실행 시 reverse mode autograd로 연결부별 그래프를 만들지 않는다.
노드 힘과 모멘트가 나온 뒤에는 2절의 동일한 투영을 사용한다.

`compute_batch`는 같은 재료 계수, device, dtype의 연결부 chord와
프레임을 모아 이 아홉 미분을 함께 계산하고, 원래의 body와 절점 번호로
되돌려 합산한다. 연결되는 body의 절점 수가 서로 같을 필요는 없다.
배치 경로와 단일 경로는 같은 에너지와 절점 하중 법칙을 사용한다.

## 5. 회전이 자유로운 FJC tether

`SingleStrandTetherInteraction`은 두 절점의 위치만 읽는다.
끝 절점 방향, 굽힘 에너지, 비틀림 에너지, 직접 절점 모멘트를 사용하지
않는다. `FJCTetherParameters.from_nucleotides`는 4절의 $L_c$ 규약만
재사용하며 $EI,GJ,L_0$는 사용하지 않는다.
기본 Kuhn 길이는 $b=1.5$ nm, 온도는 $T=300$ K이다.

이상적인 FJC에서 $x=L/L_c$와 무차원 장력 $y=fb/(k_BT)$는
$x=\mathcal L(y)=\coth y-1/y$로 연결된다.
현재 코드는 역함수의 반복 해법 대신 다음 유리 근사를 사용한다.
이 식은 [Cohen (1991)](https://doi.org/10.1007/BF00366640)의 반올림한
Padé 근사이며, 식의 형태는 [Jedynak (2015), 식 (7)](https://link.springer.com/article/10.1007/s00397-014-0802-2)에서도 확인할 수 있다.

$$
y(x)=\frac{x(3-x^2)}{1-x^2},\qquad
f(L)=\frac{k_BT}{b}y(x),\qquad 0\le x<1.
$$

이는 FJC 근사이며 짧은 ssDNA의 실험 force–extension 곡선을 따로 맞춘
재료식은 아니다. 작은 변형에서는 $f\simeq3k_BT L/(bL_c)$이다.
힘에 대응하는 벡터좌표 포텐셜을 적분하면 다음 식을 얻는다.

$$
U(L)=\frac{k_BT L_c}{b}
\left[\frac{x^2}{2}-\ln(1-x^2)\right],\qquad U(0)=0.
$$

기본 regularization 기준은 $x_*=0.98$이다. 코드와 동일하게
$z=\min(x,x_*)$로 두면 기준 이후의 접선 연장까지 한 식으로 쓸 수 있다.

$$
\begin{aligned}
y'(z)&=\frac{3+z^4}{(1-z^2)^2},\\
f_{\mathrm{reg}}(L)
&=\frac{k_BT}{b}\left[y(z)+y'(z)(x-z)\right],\\
U_{\mathrm{reg}}(L)
&=\frac{k_BT L_c}{b}\left[
\frac{z^2}{2}-\ln(1-z^2)
+y(z)(x-z)+\frac12y'(z)(x-z)^2\right].
\end{aligned}
$$

따라서 힘은 기준 이후 선형으로 증가하고 에너지는 그 힘과 일치하는
이차식으로 이어진다. 이것은 수치적인 유한 연장이며 물리적 overstretching
모델이나 $L<L_c$의 강제 제약이 아니다.
`extension_fraction`, `regularized` diagnostic으로 해당 영역 진입을 확인한다.

현재 chord를 $\mathbf d=\mathbf x_B-\mathbf x_A$로 정하면 절점 하중은
다음과 같다. 코드에서는 분모를 $10^{-30}$ nm 이상으로 제한하므로
$L=0$에서 힘 벡터가 0이다.

$$
\mathbf f_A=f_{\mathrm{reg}}(L)\frac{\mathbf d}{L},
\qquad\mathbf f_B=-\mathbf f_A,\qquad
\mathbf m_A=\mathbf m_B=\mathbf0.
$$

하나의 자유 tether의 평형 길이 분포를 해석할 때 벡터좌표의 Boltzmann
밀도와 반지름 밀도를 구별한다. 등방적인 3차원 위치 자유도에서는
$p(\mathbf d)\propto e^{-U(L)/(k_BT)}$이고,
$p_L(L)\propto4\pi L^2e^{-U(L)/(k_BT)}$이다.
반지름 밀도의 $L^2$ 기하학적 인자를 포텐셜에 다시 추가하면 중복 계산이
된다. body 또는 다른 연결부가 운동을 구속하면 이 단순 자유 tether
분포를 그대로 적용할 수 없다.

같은 재료의 tether는 chord를 모아 벡터 연산으로 계산한 뒤
`index_add_`로 각 끝에 되돌린다. 동일 body의 두 절점을 잇는 경우에는
양 끝 하중을 같은 `NodalWrench`에 더한다.
기존 개요는 [FJC tether 문서](../fjc_tether.md)를 참조한다.

## 6. 무변형 기준을 저장하는 Euler–Bernoulli 연결 보

`EulerBernoulliBeamInteraction`은 $EA,EI_1,EI_2,GJ$를 직접 받는다.
첫 `compute`의 기하에서 연결 길이 $L_*$, 두 끝의 부착 프레임,
국소 chord $\mathbf d_*$와 상대 회전 $C_*$를 저장한다.
이 기준은 초기 위치와 각도 모두를 무변형 상태로 만든다.
여기서는 연결 축이 국소 세 번째 축이다.

현재 $H_A=Q_A C_A$, $H_B=Q_B C_B$에 대해

$$
\boldsymbol\ell=\mathbf x_B-\mathbf x_A,\qquad
\mathbf u=H_A^T\boldsymbol\ell-\mathbf d_*,\qquad
\boldsymbol\theta=\operatorname{Log}(C_*^T H_A^T H_B)
$$

로 두면 코드의 quadratic 에너지는 다음과 같다.

$$
\begin{aligned}
U={}&\frac{EA}{2L_*}u_3^2+\frac{GJ}{2L_*}\theta_3^2\\
&+\frac12\left(\frac{12EI_1}{L_*^3}u_2^2
+\frac{12EI_1}{L_*^2}u_2\theta_1
+\frac{4EI_1}{L_*}\theta_1^2\right)\\
&+\frac12\left(\frac{12EI_2}{L_*^3}u_1^2
-\frac{12EI_2}{L_*^2}u_1\theta_2
+\frac{4EI_2}{L_*}\theta_2^2\right).
\end{aligned}
$$

$\mathbf p=\partial U/\partial\mathbf u$,
$\mathbf h=\partial U/\partial\boldsymbol\theta$라 쓰면 전역 절점 하중은
다음과 같다. $J_l,J_r$는 각각 왼쪽·오른쪽 $SO(3)$ Jacobian이다.

$$
\begin{aligned}
\mathbf f_A&=H_A\mathbf p,\qquad\mathbf f_B=-\mathbf f_A,\\
\mathbf m_A&=\boldsymbol\ell\times\mathbf f_A
+H_A C_*J_l(\boldsymbol\theta)^{-T}\mathbf h,\\
\mathbf m_B&=-H_B J_r(\boldsymbol\theta)^{-T}\mathbf h.
\end{aligned}
$$

`SingleStrandBeamInteraction`과 달리 여기의 rest length는 배치 기하에서
정해지며, 현재 길이에 따른 ssDNA $EA(L)$ 재료식을 사용하지 않는다.

## 7. 집단 비틀림과 Morse 쌍

`CollectiveAxialTorsionInteraction`은 절점 하중을 거치지 않고 두 body의
회전 일반화 힘을 직접 반환한다. 저장한 초기 자세를 $R_{A0},R_{B0}$,
정규화한 고정 전역 축을 $\mathbf a$, 강성을 $k$라 하면 다음과 같다.

$$
\Delta=(R_B R_{B0}^T)(R_A R_{A0}^T)^T,\qquad
\psi=\mathbf a^T\operatorname{Log}(\Delta),\qquad
\boldsymbol\tau_A=k\psi\mathbf a,\quad
\boldsymbol\tau_B=-k\psi\mathbf a.
$$

diagnostic energy는 $U_{\mathrm{diag}}=k\psi^2/2$이다.
공통 축 주위의 회전이 가환하는 운동에서는 이 축 토크가 그 에너지의
미분과 일치한다. 임의의 3차원 회전에서는 $\operatorname{Log}$ 미분의
Jacobian이 필요하지만 현재 직접 토크에는 그 인자가 없다.
따라서 이 모델을 임의 자세에서 정확한 보존 비틀림 포텐셜로 해석하지 않는다.
고정 전역 축을 쓰는 모델이라는 점도 함께 적용한다.

`MorsePairInteraction`은 지정한 쌍에 다음의 중심 포텐셜을 사용한다.
$\mathbf n=(\mathbf x_B-\mathbf x_A)/r$이고 $z=e^{-a(r-r_0)}$라 하자.

$$
U(r)=\varepsilon(1-z)^2-\varepsilon,\qquad
\mathbf f_A=U'(r)\mathbf n
=2\varepsilon a(z-z^2)\mathbf n,\qquad
\mathbf f_B=-\mathbf f_A.
$$

$r>r_0$이면 인력, $r<r_0$이면 반발력이며, 직접 절점 모멘트는 0이다.
위의 미분 관계는 $r\ge10^{-12}$ nm에서 적용된다.
코드는 거리와 방향의 분모를 그 값으로 제한한다.
기준 `MorsePairInteraction`에는 자동 이웃 탐색이나 cutoff가 없다.

## 8. 외력과 점성 저항을 넣는 위치

`FunctionalInteraction`의 함수는 `(system, context, diagnostics)`를 받고
`InteractionResult`를 반환한다. 예를 들어 절점 $i$에 일정한 전역 힘
$\mathbf f_0$를 가하려면 해당 절점의 `NodalWrench.force[i]`에
$\mathbf f_0$를 넣는다. 이 경우 $U_{\mathrm{ext}}=-\mathbf f_0^T\mathbf x_i$이며,
body의 회전 하중은 자동으로
$(\mathbf x_i-\mathbf c)\times\mathbf f_0$를 포함한다.
body 전체에 이미 정의된 힘과 중심 기준 토크를 가한다면
`GeneralizedForce`를 직접 반환할 수 있다.
절점 하중과 그 투영 결과를 동시에 반환하면 같은 기여가 두 번 합산된다.

점성 저항은 과감쇠 동역학의 이동도에 들어 있다.
국소 강체 속도 $\boldsymbol\nu=(\mathbf v,\boldsymbol\omega)$와 모드 속도에
대한 저항력은 형식적으로 다음과 같다.

$$
\mathbf h_{\mathrm{drag}}=-Z_{\mathrm{rigid}}\boldsymbol\nu,\qquad
\mathbf Q_{\mathrm{drag}}=-\Gamma\dot{\mathbf q},\qquad
\mu_{\mathrm{rigid}}=Z_{\mathrm{rigid}}^{-1},\qquad
\mu=\Gamma^{-1}
$$

여기서 역행렬 표기는 해당 자유도에서 역이 존재하는 경우이며,
일부 입력 변환에서는 pseudoinverse를 사용한다.
적분기는 주어진 이동도로 힘을 속도·변위로 바꾸므로 위 저항을 별도
interaction으로 다시 더하지 않는다.
강체의 전역 일반화 하중은 이동도 적용 전에
$(R^T\mathbf F,R^T\boldsymbol\tau)$로 body 좌표계에 옮긴다.
모드에는 탄성 복원력 $-Kq$, 투영된 상호작용력, 선택한 내부 closure의
평균 힘이 함께 들어간다.
확률 잡음과 시간 적분은 상호작용 계산과 구별되는 적분기 연산이다.

## 9. 구현과 식을 함께 읽을 때

새 상호작용을 추가할 때에는 위치·회전의 가상 변수를 먼저 정하고,
그 가상일에 맞는 힘과 모멘트를 반환한다. 절점 수준에서 시작하면
body의 지레팔 토크와 모드 투영을 공통 코드가 처리한다.
매개변수가 context에 의존하면 같은 힘 평가 시점의 값을 사용한다.
시간에 따라 바뀌는 매개변수의 에너지는 외부 구동에 따라 달라질 수 있다.

기준 구현의 에너지는 진단 경로에서만 계산될 수 있고,
거리 제한·cutoff·회전 근사의 영향을 그대로 가진다.
특정 계산의 에너지 해석은 해당 상호작용의 위 조건과 함께 적용해야 한다.

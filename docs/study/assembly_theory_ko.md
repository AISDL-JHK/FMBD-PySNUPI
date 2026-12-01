# 수용액 자기조립 시뮬레이션 공부 노트: 원거리 확산, 근거리 MC, FMBD

> 기준: FMBD-SNUPI `964f0d5`, 2026-11-16. 현재 코드를 설명하는 학습 문서이며 새로운 물리 모델의 제안서가 아니다.
> FMBD 내부의 축소 지배방정식·POD–OU·시간 적분 유도는 [FMBD 이론 공부 노트](fmbd_theory_ko.md)를 먼저 또는 함께 읽는다.
> 본문의 기호는 일반 문자로 표기하고, 유도와 계산식은 모두 독립된 블록 수식으로 제시한다.

## 목차와 학습 목표

1. [무엇을 근사하는가](#1-무엇을-근사하는가)
2. [상태·좌표·단위](#2-상태좌표단위)
3. [클러스터 확산계수 유도](#3-클러스터-확산계수-유도)
4. [원거리: 보호영역과 첫 통과시간](#4-원거리-보호영역과-첫-통과시간)
5. [중간거리 BUFFER와 적응 시간 간격](#5-중간거리-buffer와-적응-시간-간격)
6. [근거리 MC와 수락·거절](#6-근거리-mc와-수락거절)
7. [퍼텐셜·힘·접촉·도킹](#7-퍼텐셜힘접촉도킹)
8. [FMBD 전환과 공통 물리시계](#8-fmbd-전환과-공통-물리시계)
9. [도킹 이후 relaxation과 강체화](#9-도킹-이후-relaxation과-강체화)
10. [GPU 가속의 의미와 검증](#10-gpu-가속의-의미와-검증)
11. [복습 문제와 짧은 해설](#11-복습-문제와-짧은-해설)
12. [코드·기존 문서·참고 자료](#12-코드기존-문서참고-자료)

**공부 순서.** 처음에는 1–3절로 상태와 확산을 이해하고, 4–6절의 서로 다른 이동 방법을 비교한다. 7–9절에서는 이동이 어떻게 조립 사건으로 이어지는지 따라간다. 마지막으로 10–11절에서 알고리즘의 정확도와 해석 범위를 점검한다.

이 문서에서 구분하는 세 수준은 다음과 같다.

- **일반 이론:** 평형 분포·Langevin 방정식·Metropolis–Hastings가 요구하는 조건.
- **현재 구현:** 실제 시간 간격, 조건문, 샘플링 방법과 상태 저장 방식.
- **모델 근사:** 내부 강체화, 고정 이동도, 원거리 등방화처럼 계산량을 줄이기 위해 물리를 단순화한 부분.

## 1. 무엇을 근사하는가

### 1.1 출발점: 모든 물체를 항상 유연체로 적분한다면

물체 수가 B, 물체당 내부 모드 수가 m이면 FMBD 상태의 좌표 수는 대략 다음과 같다.

$$
N_{\mathrm{coord}}\simeq B(6+m).
$$

멀리 떨어진 물체도 매번 형상을 복원하고 노드 힘을 조립하면, 실제 상호작용이 거의 없는 시간에 계산을 많이 쓴다.

그렇다고 멀리 있는 물체의 시간을 멈추면 상대 확산과 만남 시간이 틀어진다. 자기조립 알고리즘의 핵심은 **같은 물리시간 동안 필요한 자유도와 힘 평가만 선택하는 것**이다.

현재 실험 경로는 다음처럼 나눈다.

| 영역/상태 | 이동 방법 | 내부 형상 | 주요 계산 |
| --- | --- | --- | --- |
| 충분히 먼 무상호작용 영역 | 보호구 안의 첫 통과시간 FPT | 고정 | 다음 탈출시간·조건부 위치 |
| 중간거리 BUFFER | 적응 간격의 강체 Brownian 이동/MC 경로 | 고정 | 거리·보호영역·작은 접근 스텝 |
| 근거리 DMC | 보통 10 ps 강체 제안과 에너지 MH | 고정 | 포획·정전기 에너지와 수락·거절 |
| 실제 접촉/도킹/relaxation | 유연 다물체 FMBD | 내부 모드까지 변화 | 힘·토크·모드 힘, 5 ps 적분 |

원거리 FPT는 단순히 “MC 스텝을 크게 한 것”과 다르다. 흡수 경계를 처음 만나는 시간의 분포를 사용한다. 반면 BUFFER는 작은 Gaussian 이동을 여러 번 하는 시간 이산화 방법이다.

### 1.2 두 공개 실행 경로를 혼동하지 않기

현재 패키지에는 서로 다른 목적의 두 coordinator가 있다.

| 구분 | `AssemblySimulation` | `CampaignAssemblySimulation` |
| --- | --- | --- |
| 목적 | 사용자 퍼텐셜을 받는 일반 Torch 경로 | 기존 6-helix 조립 실험의 가속 프리셋 |
| 사용자 에너지/힘 | 명시적 API로 제공 | 보정된 capture/Morse/DH 수식을 유지 |
| 원거리 FPT | 일반적인 FPT 점프를 하지 않음 | 보호구 FPT와 GPU 상주 경로 사용 |
| 근거리 처리 | 유한 범위 상호작용 영역에 들어오면 보수적으로 FMBD | 강체 DMC와 3 nm handoff를 구분 |
| 모델 조건 | 하나의 공유 BodyModel, NMA, residual OU 없음 | 동일 882-node 6-helix 프리셋, NMA, OU 없음 |
| 아래의 110 nm 등 특정 수치 | 해당하지 않음 | 프리셋의 구현 정책 |

따라서 “FMBD 패키지의 모든 어셈블리는 원거리 FPT를 한다”거나 “일반 사용자 퍼텐셜도 CUDA 패킷 안에서 자동 평가된다”고 읽으면 안 된다. 이 노트의 수치 예시는 별도 표시가 없으면 **현재 campaign 프리셋**을 뜻한다.

## 2. 상태·좌표·단위

### 2.1 유연한 물체와 강체 클러스터

물체 b의 FMBD 상태를

$$
\mathcal Q_b=(\mathbf c_b,\mathbf R_b,\mathbf q_b),\qquad
\mathbf x_{bi}=\mathbf c_b+\mathbf R_b\mathbf y_{bi}(\mathbf q_b)
$$

로 쓴다. c_b는 기준 원점, R_b는 전체 회전, q_b는 내부 변형이다.

여러 물체가 강체 클러스터 A를 이루면 새로운 전체 pose (C_A, Q_A)와 고정 상대 데이터를 사용한다.

$$
\mathbf c_b=\mathbf C_A+\mathbf Q_A\boldsymbol\rho_b,\qquad
\mathbf R_b=\mathbf Q_A\bar{\mathbf R}_b,\qquad b\in A.
$$

강체 MC 중에는 상대 위치 ρ_b, 상대 회전 R̄_b, 내부 좌표 q_b가 고정된다. “도킹 후 MC를 다시 한다”는 것은 각 단량체를 독립적으로 움직인다는 뜻이 아니라 **클러스터 전체 pose만 움직인다**는 뜻이다.

### 2.2 단위와 시계

| 기호/기록 | 의미 | 단위 |
| --- | --- | --- |
| c, x, a, r | 위치·보호반경·거리 | nm |
| U, kBT | 에너지 | pN nm |
| θ | 회전 벡터 | rad |
| t, h | 기본 framework 시간·간격 | ps |
| `time_us`, 원거리 helper 시간 | 물리시간 | µs |
| 도킹 dwell, relaxation | 지속시간 | ns |
| `wall_limit_s` | 실제 계산시간 제한 | s |

$$
1\,\mu\mathrm s=10^6\,\mathrm{ps},\quad
1\,\mathrm{ns}=10^3\,\mathrm{ps},\quad
100\,\mathrm{ms}=100000\,\mu\mathrm s.
$$

열에너지의 단위 환산은 다음과 같으며, 300 K에서는 약 4.142 pN nm이다.

$$
k_BT=(0.013806504\,\mathrm{pN\,nm/K})T.
$$

원거리 코드가 확산계수 D를 nm²/µs로 저장하면 nm²/ps 값에 백만을 곱한다. 회전·교차 확산 블록도 같은 시간 단위 변환을 적용한다.

### 2.3 주기경계

정육면체 박스 길이가 L이면 최소영상 변위는

$$
\Delta\mathbf r_{\rm MI}=\Delta\mathbf r-L\operatorname{round}(\Delta\mathbf r/L)
$$

이다. 다만 긴 결합체를 구성할 때는 각 중심을 따로 박스에 넣고 평균하면 안 된다. 경계를 가로지르는 연결체는 하나의 일관된 이미지로 먼저 풀어야 길이·저항·회전반경이 맞는다. 일반 Torch 경로는 결합 그래프를 따라 이를 수행한다. campaign도 FMBD 전환 때 coherent image를 만들지만, 아주 큰 클러스터의 주기 이미지 해석은 별도 검증 대상이다.

## 3. 클러스터 확산계수 유도

### 3.1 단량체 확산계수를 그대로 쓰면 왜 틀리는가

저 Reynolds 수에서 속도와 마찰력의 관계는 선형이다. 단량체의 6차원 저항을 Z_b라 하면 클러스터에 넣었을 때는 각 물체의 병진뿐 아니라 **클러스터 회전에 의한 원거리 물체의 병진**도 저항에 기여한다.

공통 원점 O에서의 강체 속도를

$$
\mathbf V=\begin{bmatrix}\mathbf u_O\\\boldsymbol\omega\end{bmatrix},\qquad
\mathbf v_b=\mathbf u_O+\boldsymbol\omega\times\mathbf r_b
$$

로 쓰자. 외적 행렬을 다음과 같이 정의한다.

$$
[\mathbf r]_\times\mathbf a=\mathbf r\times\mathbf a.
$$

그러면 물체의 속도를 공통 속도에 연결하는 식은 다음과 같다.

$$
\begin{bmatrix}\mathbf v_b\\\boldsymbol\omega\end{bmatrix}
=\mathbf G_b\mathbf V,\qquad
\mathbf G_b=\begin{bmatrix}\mathbf I&-[\mathbf r_b]_\times\\0&\mathbf I\end{bmatrix}.
$$

물체의 저항을 공통 공간 축으로 회전시키는 행렬은 다음과 같다.

$$
\mathbf T_b=\operatorname{diag}(\mathbf R_b,\mathbf R_b).
$$

물체 사이 유체역학적 상호작용을 생략하면 소산률은 합으로 주어진다.

$$
\mathcal P=\sum_{b\in A}(\mathbf G_b\mathbf V)^T
\mathbf T_b\mathbf Z_b\mathbf T_b^T(\mathbf G_b\mathbf V)
=\mathbf V^T\mathbf Z_A\mathbf V.
$$

따라서 현재 강체 클러스터 모델은

$$
\boxed{\mathbf Z_A=\sum_{b\in A}\mathbf G_b^T\mathbf T_b\mathbf Z_b\mathbf T_b^T\mathbf G_b,\quad
\boldsymbol\mu_A=\mathbf Z_A^{-1},\quad\mathbf D_A=k_BT\boldsymbol\mu_A.}
$$

물체 사이 HI를 생략한 저항 합산 근사이다. 실제 용액에서의 hydrodynamic shielding이나 lubrication까지 정확히 포함한다는 뜻은 아니다.

### 3.2 직관적인 두 물체 예

각 물체가 등방 병진 저항 ζ_t, 회전 저항 ζ_r를 갖고 원점의 x축 양쪽으로 거리 a만큼 떨어져 있다고 하자.

- 병진 저항은 두 단량체 저항의 합이 되어 병진 확산이 작아진다.
- y축 회전 저항에는 물체 중심의 병진 운동에 따른 항이 추가된다.

$$
\zeta_{t,\mathrm{pair}}=2\zeta_t,\qquad
\zeta_{r,y,\mathrm{pair}}=2\zeta_r+2\zeta_ta^2.
$$

따라서 같은 개수라도 긴 사슬과 조밀한 덩어리는 회전 확산이 다르다.

클러스터 크기가 n배라고 회전 확산을 무조건 단량체 값의 n분의 1로 설정할 수 없다. 구성체가 원점에서 얼마나 떨어져 있는지가 중요하다.

### 3.3 병진–회전 결합과 이동도 중심

$$
\mathbf D_A=\begin{bmatrix}\mathbf D_{tt}&\mathbf D_{tr}\\\mathbf D_{rt}&\mathbf D_{rr}\end{bmatrix},
\qquad \mathbf D_{rt}=\mathbf D_{tr}^T.
$$

전체 행렬이 대칭이어도 D_tr 자체가 대칭일 필요는 없다. 임의 원점에서는 이 비대칭 부분이 좌표 표현의 열적 병진 drift를 만든다.

6×6 확산행렬 전체에 nm²/시간이라는 한 단위를 붙이지 않는다. 병진 블록은 nm²/시간, 병진–회전 블록은 nm·rad/시간, 회전 블록은 rad²/시간이다. rad를 무차원으로 취급하더라도 어떤 좌표의 공분산인지 유지해야 한다.

$$
\mathbf w=\begin{bmatrix}D_{tr,32}-D_{tr,23}\\D_{tr,13}-D_{tr,31}\\D_{tr,21}-D_{tr,12}\end{bmatrix}.
$$

현재 클러스터 구성은 다음 방정식으로 원점 이동 a를 구한다.

$$
(\operatorname{tr}\mathbf D_{rr}\,\mathbf I-\mathbf D_{rr})\mathbf a=\mathbf w.
$$

이동도 중심에서는 D_tr가 대칭이 되지만 **교차 블록이 반드시 0이 되는 것은 아니다**. 원점을 바꾸면 기하와 확산행렬도 함께 변환해야 한다. 중심 위치만 바꾸고 기존 행렬을 그대로 쓰면 다른 물리 모델이다.

### 3.4 6차원 열적 제안

$$
\mathbf L_A\mathbf L_A^T=2\mathbf D_A,\qquad
\begin{bmatrix}\Delta\mathbf v\\\Delta\boldsymbol\theta\end{bmatrix}
=\sqrt h\,\mathbf L_A\boldsymbol\xi,\quad\boldsymbol\xi\sim\mathcal N(0,\mathbf I_6).
$$

한 6차원 난수 벡터에서 병진과 회전을 함께 만들기 때문에 교차 공분산을 보존한다. 병진용·회전용 난수를 서로 독립적으로 생성하면 같은 D_A의 Brownian 운동이 아니다.

현재 일반 MC와 campaign 근거리 MC의 pose 제안은

$$
\boxed{\mathbf C'=\mathbf C+\mathbf Q\operatorname{Exp}([\Delta\boldsymbol\theta/2]_\times)\Delta\mathbf v,
\qquad\mathbf Q'=\mathbf Q\operatorname{Exp}([\Delta\boldsymbol\theta]_\times).}
$$

이 가운데 반회전은 병진·회전이 결합된 이동을 서로 맞추기 위한 기하학적 구성이다. FMBD의 “중간 상태에서 힘을 다시 평가하는 midpoint 적분기”와 이름이 비슷해도 같은 알고리즘은 아니다. 반회전이 들어간 이 제안은 증가량 부호를 동시에 바꾸면 역이동이 된다.

## 4. 원거리: 보호영역과 첫 통과시간

### 4.1 힘이 정확히 0인 영역에서만 생략한다

원거리 가속의 출발점은 “힘이 작아 보인다”가 아니라 **허용한 모든 위치·방향에서 사용 중인 상호작용이 0임을 보증하는 영역**이다. 무한 범위 퍼텐셜을 임의로 무시하면 원래 모델과 다른 과정이 된다.

현재 프리셋은 실제 cutoff가 있는 capture/Morse/DH 모델이다. 중심으로부터 모든 노드를 포함하는 클러스터 반경을 r_A, 최소영상 중심 거리를 d_AB라 하면 노드 간 거리에 대한 하한은

$$
\min_{i\in A,j\in B}|\mathbf x_i-\mathbf x_j|\ge d_{AB}-r_A-r_B.
$$

각 중심의 보호반경을

$$
\boxed{a_A=\frac12\min_{B\ne A}(d_{AB}-r_A-r_B-7\,\mathrm{nm})}
$$

로 선택한다. 두 보호반경은 다음 부등식을 만족한다.

$$
a_A+a_B\le d_{AB}-r_A-r_B-7\,\mathrm{nm}.
$$

따라서 양쪽 중심이 자기 보호구 안에 머무르는 동안 적어도 7 nm 여유를 유지한다. 반경은 모든 방향을 덮기 때문에 클러스터가 회전해도 이 기하학적 경계는 유지된다.

일반 클러스터 FPT는 모든 a_A의 최솟값이 **110 nm 이상**일 때 사용한다. 이것은 포획거리도, 실제 접합면 거리도 아니다. 첫 통과 가속을 사용할 만큼 공간이 충분한지 정하는 계산 정책이다.

### 4.2 등방 확산의 흡수구 문제

보호구 중심에서 출발하는 점의 확산밀도 p는

$$
\partial_t p=D\nabla^2p,\qquad p(|\mathbf r|=a,t)=0,\qquad
p(\mathbf r,0)=\delta(\mathbf r)
$$

를 만족한다. 경계의 0 조건은 보호구를 **처음 벗어나면 그 경로를 종료**한다는 뜻이다. 생존확률은

$$
S(t)=\int_{|\mathbf r|<a}p(\mathbf r,t)d\mathbf r,
\qquad \Pr(\tau\le t)=1-S(t).
$$

다음 무차원 시간 u를 쓰면 생존확률을 급수로 표현할 수 있다.

$$
u=\frac{Dt}{a^2}.
$$

$$
S(u)=2\sum_{n=1}^{\infty}(-1)^{n+1}\exp(-n^2\pi^2u),\qquad u>0.
$$

작은 u에서는 거의 같은 항의 차로 정확도를 잃을 수 있다. 현재 helper는 작은 시간의 image 전개와 큰 시간의 생존확률 급수를 나누어 쓰고, 역 CDF를 수치적으로 푼다. 이것은 Gaussian 시간 스텝으로 경계 통과를 근사하는 것과 다르며, 급수 절단·근 찾기 오차는 남는다.

평균 탈출시간 T(r)는 시작 반지름 r에서의 탈출시간 기대값이다. 이는 다음 Poisson 문제를 만족한다.

$$
T(r)=\mathbb E[\tau\mid r],\qquad
D\nabla^2T=-1,\qquad T(a)=0.
$$

이를 풀면 다음과 같다.

$$
T(r)=\frac{a^2-r^2}{6D},\qquad\boxed{\mathbb E[\tau\mid r=0]=\frac{a^2}{6D}}.
$$

보호반경이 두 배면 평균 한 번의 원거리 점프가 진행하는 물리시간은 네 배가 된다. 반대로 농도가 올라가 보호반경이 줄면 FPT 가속의 이점도 줄 수 있다.

수치 예로 보호반경이 110 nm, 등방 확산계수가 154.403862857 nm²/µs이면 한 독립 보호구의 평균 탈출시간은 약 **13.06 µs**이다. 여러 보호구 중 가장 이른 사건을 택하는 실제 공통 시간은 이 한 구의 평균보다 짧아질 수 있다.

### 4.3 여러 클러스터를 같은 사건 시각으로 진행한다

각 클러스터의 무차원 탈출시간 샘플 U_A를 물리시간으로 환산한다.

$$
\tau_A=\frac{a_A^2}{D_A}U_A.
$$

그리고 가장 이른 탈출시각까지만 진행한다.

$$
\Delta t=\min_A\tau_A
$$

까지만 전 계를 진행한다. 가장 먼저 탈출한 winner의 위치는 구 표면의 균일 방향이다. 나머지는 그 시각까지 살아남았다는 조건을 만족해야 한다.

$$
\boxed{p(\mathbf r,\Delta t\mid\tau>\Delta t)=p_{\rm killed}(\mathbf r,\Delta t)/S(\Delta t).}
$$

nonwinner를 무제약 Gaussian으로 옮기면, 이미 경계를 나갔다 돌아온 경로까지 포함하므로 다른 확률과정이 된다. 현재 `ResidentFPT`는 **no-passage 조건부 위치**를 실제로 샘플링한다. 사건 후에는 보호구를 다시 만들며, 사용하지 않은 미래 탈출시간을 버린다.

물리 종료시각이 먼저 오면 그 시각으로 시간을 제한하고 모든 물체를 no-passage 조건으로 진행한다. 이때 winner가 없다는 표시가 필요하다.

### 4.4 정확한 구 FPT와 실제 다물체 근사의 경계

구 FPT 수학은 **등방·무력·중심 출발 병진 확산**의 문제에 해당한다. 현재 campaign은 강체 클러스터의 병진 확산을

$$
D_A^{\rm iso}=\tfrac13\operatorname{tr}\mathbf D_{A,tt}
$$

로 등방화해 그 문제에 대입한다. 방향은 별도 회전 Brownian walk로 전파하거나, 충분한 mixing 시간 뒤 균일 quaternion으로 재샘플링한다.

따라서 원거리 경로에서는 근거리 6차원 제안의 병진–회전 상관과 방향 의존 병진 확산을 그대로 유지하지 않는다. 다음 두 문장은 서로 다르다.

- “구 FPT helper가 정확한 첫 통과·조건부 분포를 수치 샘플링한다.”
- “전체 이방성 유연 다물체 Brownian dynamics를 정확히 건너뛴다.”

현재 구현은 앞 문장을 목표로 하며, 뒤 문장은 성립하지 않는다. 원거리 등방화·회전 mixing 정책은 명시적인 물리 근사이다.

## 5. 중간거리 BUFFER와 적응 시간 간격

### 5.1 보호구가 작아졌지만 아직 접촉하지 않았을 때

보호반경이 110 nm보다 작아졌다고 즉시 FMBD를 시작하면 여전히 무상호작용인 구간을 비싸게 계산한다. 반대로 한 번에 큰 Gaussian 점프를 하면 결합 부위를 지나칠 수 있다. BUFFER는 이 사이를 연결한다.

일반 클러스터 GPU 상주 경로에서 현재 gap g에 따른 간격은 다음과 같다. 여기서는 원거리 코드의 µs 단위를 사용한다.

$$
h(g)=\begin{cases}
10^{-5}\,\mu\mathrm s=10\,\mathrm{ps},&g\le8.5\,\mathrm{nm},\\
\min\left(10^{-3},\max\left(10^{-5},
\dfrac{[0.1\max(0.05,g-6)]^2}{4D_*}\right)\right)\,\mu\mathrm s,&g>8.5\,\mathrm{nm},
\end{cases}
$$

여기서 코드의 D*는 154.4038628574113 nm²/µs로 설정된 스케줄 보정 상수이다. 각 클러스터의 실제 제안 공분산은 별도로 그 클러스터의 D_A를 사용한다. 이 숫자를 모든 결합체의 물리 확산계수라고 해석하면 안 된다.

이 스케줄의 의도는 gap에서 포획 cutoff 6 nm를 뺀 여유거리의 작은 일부만 전형적인 확산 이동으로 쓰는 것이다. 확산 길이가 여유거리보다 작아지도록 하여 접근 시 더 세밀하게 관찰한다. 전형적인 확산 길이의 크기 관계는 다음과 같다.

$$
\ell_{\mathrm{diff}}\sim\sqrt{Dh}.
$$

 그러나 Gaussian 이동은 꼬리가 무한하므로 **유한 endpoint 스텝이 연속 경로의 모든 통과를 보증하지는 않는다**.

### 5.2 패킷은 물리 간격과 다르다

`mc_packet_steps=64`는 최대 64개의 MC 스텝을 GPU에 맡긴다는 뜻이다. 64배 큰 물리 스텝을 한 번 수행한다는 뜻이 아니다. 패킷 내부에서도 각 스텝의 거리·간격·제안·수락·시간 갱신을 수행하고, handoff/FPT 기회/출력시각/종료조건을 만나면 일찍 반환한다.

동일한 singleton만 있는 초기 구간에는 별도 `ResidentSearch` 최적화가 사용될 수 있다. 이 helper에는 몸체 수·결합 없음·내부 모드 좌표가 0인 고정 형상 같은 제약과 FPT/BUFFER의 110/122.5 nm hysteresis가 있다. 이를 일반적인 모든 클러스터의 보편적 분기식으로 외우지 않는다. 큰 cohort나 aggregate는 일반 클러스터 경로를 사용한다.

이 singleton 전용 `ResidentBuffer`는 현재 무력 영역이라고 판단한 동안 Brownian pose를 직접 진행하며 매 제안마다 에너지 MH를 수행하지 않는다. 가까워지면 다음 기하 검사에서 DMC로 전환한다. 반면 일반 `ResidentClusterMC`는 old/trial 상호작용 경계를 검사하고 필요한 경우 순차 에너지 MH를 수행한다. 같은 BUFFER라는 이름만으로 두 구현이 모든 endpoint 초과를 동일하게 처리한다고 가정하지 않는다. 작은 rms 접근 간격은 유용한 수치 정책이지만 연속시간 무접촉 보증은 아니다.

## 6. 근거리 MC와 수락·거절

### 6.1 Metropolis–Hastings의 출발점

보존 에너지 U(X)를 갖는 상태 X의 목표 평형밀도와 역열에너지를 다음처럼 정의하자.

$$
\pi(X)\propto e^{-\beta U(X)},\qquad\beta=\frac{1}{k_BT}.
$$

현재 상태 X에서 제안 상태 Y를 생성하는 밀도를 q(Y|X)라 쓰면, 상세균형을 만족하는 수락률은 다음과 같다.

$$
\boxed{\alpha(X,Y)=\min\left[1,e^{-\beta[U(Y)-U(X)]}
\frac{q(X\mid Y)}{q(Y\mid X)}\right].}
$$

고정 간격·가역 대칭 제안에 한해 밀도비가 1이 되어

$$
\alpha=\min(1,e^{-\beta\Delta U})
$$

로 줄어든다. 좌표에 회전이 있으면 기준 측도는 병진 Lebesgue 측도와 회전 Haar 측도의 곱으로 생각한다. 현재 반회전 pose 제안은 역이동의 일관성을 위해 설계돼 있다.

### 6.2 현재 스텝에서 수행하는 일

1. 각 비활성 강체 클러스터의 현재 D_A로 6차원 제안을 만든다.
2. 잠재적으로 상호작용하는 이동은 순서대로 ΔU를 계산한다.
3. 균일 난수로 평가한 아래의 로그 수락조건을 만족하면 수락한다.
4. 거절하면 그 클러스터의 pose를 이전 값으로 복원한다.
5. 한 sweep에서 **물리시간은 수락 여부와 무관하게 h만큼** 진행한다.

$$
\log u<-\frac{\Delta U}{k_BT},\qquad u\sim\mathcal U(0,1).
$$

시계가 수락 횟수만 세면 장벽 가까이에서 시간이 느리게 흐르는 다른 모델이 된다. `mc_attempts`, `mc_accepted`, `mc_sweeps`, 물리시간은 다른 통계이다.

현재 스케줄 상수 정도의 등방 확산계수 154.403862857 nm²/µs를 단순 예로 쓰면, 10 ps 한 번의 단일 입자와 독립적인 동일 두 입자의 상대 rms 이동은 다음과 같다.

$$
\ell_{\mathrm{single,rms}}=\sqrt{6Dh}\simeq0.0963\,\mathrm{nm},\qquad
\ell_{\mathrm{relative,rms}}=\sqrt{12Dh}\simeq0.136\,\mathrm{nm}.
$$

이는 실제 이방성 클러스터의 모든 방향을 대신하는 값이 아니라 시간 간격의 크기를 이해하기 위한 계산이다.

### 6.3 힘 drift를 별도로 더하지 않는 이유

작은 병진 제안 δ와 그 에너지 변화를 다음처럼 근사하자.

$$
\delta\sim\mathcal N(0,2Dh\mathbf I),\qquad
\Delta U\simeq\nabla U\cdot\delta.
$$

작은 스텝에서 Metropolis의 비대칭 수락이 평균 이동을 만든다.

$$
\mathbb E[\delta\alpha]\simeq-\beta Dh\nabla U=\mu\mathbf Fh,
\qquad D=k_BT\mu.
$$

즉 에너지 수락·거절이 작은 간격 한계에서 힘에 의한 drift를 재현하는 방향으로 작용한다. 같은 제안에 이동도·힘·시간 간격의 곱으로 주어지는 결정론적 drift를 그냥 추가하면서 기존 대칭 수락률을 유지하면 중복 또는 제안밀도 오류가 생긴다. drift가 있는 제안에는 일반적으로 다른 MH 보정이 필요하다.

### 6.4 평형 샘플링과 실제 동역학의 정확도는 다르다

고정 간격 대칭 MC가 원하는 평형분포를 보존하더라도 유한 스텝에서 도달시간·회전 확산·결합률까지 정확하다는 결론은 나오지 않는다. 제안 크기가 커지면 수락률이 낮아지고 경로의 시간 통계가 바뀐다.

또한 현재 BUFFER는 상태 X에 따라 시간 간격 h가 달라진다. 일반적으로

$$
q(Y\mid X;h(X))\ne q(X\mid Y;h(Y)).
$$

현재 campaign의 수락식은 이 간격 변화의 일반 Hastings 비를 넣지 않는다. 따라서 전체 적응 간격·routing·강체화가 합쳐진 hybrid를 “유한 스텝에서 엄밀하게 상세균형을 만족하는 전역 MCMC”라고 주장하면 안 된다. near 10 ps 영역의 간격 수렴, 평형 분포, 첫 만남/결합률을 따로 검증해야 한다. 출력의 물리시간 해석과 상태별 체류시간 가중도 함께 살핀다.

## 7. 퍼텐셜·힘·접촉·도킹

### 7.1 넓은 포획 우물과 좁은 도킹 우물

현재 프리셋의 하나의 대응 노드 쌍에 대한 넓은 포획 에너지는

$$
U_{\rm cap}(r)=-k_BT\log\left[1+(e^{\epsilon/k_BT}-1)S_{4,6}(r)
e^{-(r-r_0)^2/(2w^2)}\right]
$$

형태이다. S₄,₆은 4–6 nm 구간의 매끄러운 switch이며, 프리셋 파라미터는 다음과 같다.

$$
\epsilon=8k_BT,\qquad w=1\,\mathrm{nm}.
$$

여기에 좁은 Morse 항을 더한다.

$$
U_{\rm dock}(r)=D_M\left[e^{-2a(r-r_M)}-2e^{-a(r-r_M)}\right]S_{1,2}(r).
$$

한 계면에는 6개 대응 노드 쌍이 있다. r_M은 무조건 0이 아니며, DH 반발과 함께 목표 밀착 자세가 힘·토크 균형을 이루도록 보정된 값이다. 포획 깊이와 Morse 깊이를 합한 값이 실험 결합 자유에너지라는 보장은 없다.

힘은 반드시 전체 에너지의 도함수여야 하므로 switch의 미분도 포함한다. 원래 에너지 U₀와 switch S의 곱을 미분하면 다음과 같다.

$$
F_r=-\frac{d}{dr}[U_0S]=-U_0'S-U_0S'.
$$

두 번째 항을 빼먹으면 MC 에너지와 FMBD 힘이 다른 물리 모델이 된다.

### 7.2 정전기와 제외쌍

사용 중인 DH는 차폐 정전기와 실제 radial cutoff를 갖는다. 결합해야 하는 상보적 노드 쌍은 정해진 제외 목록으로 처리하지만, 해당 노드와 상대의 **모든** 노드 사이 반발을 임의로 없애지는 않는다.

빠른 에너지 평가의 neighbor list는 물리 페어 도메인 자체가 아니다. cutoff에 skin을 더해 후보를 만들고, 변위가 skin 조건을 깨면 다시 구성한다. 캐시한 현재 에너지·형상·최소거리는 MC 수락이나 FMBD 변형으로 무효화될 수 있으므로 적절히 갱신해야 한다.

### 7.3 접촉, 만남, 도킹, 결합 그래프

| 이름 | 현재 모델에서 뜻하는 것 | 뜻하지 않는 것 |
| --- | --- | --- |
| 근접/guard | 정확한 거리·힘 평가를 더 해야 하는 상태 | 화학 결합 |
| handoff | 자유 호환 포트가 3 nm 이내여서 FMBD를 시작 | 도킹 확정 |
| `fmbd_system_built` | 활성 물체/결합 구성에 맞춰 실행계를 생성·재구축 | 항상 새로운 고유 만남 |
| `docked` | 정한 거리·에너지 조건이 dwell 동안 지속 | 원자 수준 hybridization 관측 |
| bond edge | 점유와 클러스터를 관리하는 연결 | 무한 강도의 기계적 구속 |
| `rigidification` | 현재 결합체 형상을 강체 MC에 저장 | 열평형 증명 |

프리셋의 확정 조건은 6개 대응 거리 각각이 약 0.82–1.17 nm 이하이고, 해당 포획+도킹 에너지가 약 −76.199 kBT 이하인 상태가 10 ns 지속되는 것이다. 정확한 숫자는 frozen calibration에서 읽는다.

판정은 저장/검사 시점에서 수행되므로 그 사이의 짧은 이탈을 전부 관찰한 것은 아니다. campaign은 FMBD 500 step마다 검사하는 경로가 있으므로 5 ps일 때 검사 간격은 2.5 ns이다. 일반 Torch coordinator의 검사 주기는 별도이다.

## 8. FMBD 전환과 공통 물리시계

### 8.1 활성 그룹은 결합 클러스터와 다르다

**결합 클러스터**는 등록된 bond graph의 연결 성분이다. **활성 FMBD 그룹**은 서로 힘을 주고받거나 접근 중이어서 함께 유연체 계산해야 하는 성분이다. 아직 도킹하지 않은 두 단량체도 하나의 활성 그룹일 수 있다. 반대로 독립적인 이합체 두 개가 서로 멀면 두 활성 그룹 또는 두 강체 MC 클러스터일 수 있다.

campaign은 자유 포트 handoff, 실제 노드 거리 guard, 기존 활성 여부, 강체화 준비 상태와 남은 relaxation을 함께 검사한다. 대략 7/8.5 nm guard와 3 nm 포트 handoff는 역할이 다르며, 110 nm FPT 보호반경과도 다르다.

### 8.2 전달하는 상태

MC → FMBD에서는 현재 내부 좌표 q_b, 회전 R_b, 원점 c_b를 전달한다. 내부 좌표를 0으로 되돌리거나 단량체 기준 자세로 다시 놓지 않는다. 내부 좌표가 0인 초기 singleton 전용 helper의 조건과, 이미 변형된 결합체의 재진입 상태를 구분해야 한다.

FMBD → MC에서는 현재 내부 형상과 상대 자세를 저장하고 클러스터 저항·이동도·반경을 다시 만든다. 유연체 동안 형상이 변했으므로 이전 sphere radius나 에너지 캐시를 그대로 신뢰할 수 없다.

현재 campaign의 FMBD는 내부 선형 NMA와 Euler Brownian 5 ps, pose/modal Brownian 활성, residual OU 없음이다. 패키지에 선택적 비선형 FE provider가 존재한다고 해서 이 campaign의 `build_fmbd()`가 자동으로 그 provider를 등록하는 것은 아니다. 사용 여부는 실제 `Simulation.internal_force_model` 구성으로 확인한다.

현재 일반 `AssemblySimulation`의 생성자도 내부 `Simulation`에 비선형 provider를 전달하는 인자를 공개하지 않는다. 비선형 내부력의 core API와, 이를 어셈블리 coordinator에 연결하는 기능을 구분한다. 앞서 수행한 독립 8합체 선형/비선형 비교는 별도 구성한 `Simulation` 실험이다.

### 8.3 10 ps의 한 공통 구간

외부 MC 클러스터와 활성 FMBD 그룹이 함께 있을 때:

```text
공통 시작 t
  외부 강체 클러스터: MC 10 ps      ──────── t+10 ps
  활성 유연 그룹:    FMBD 5 ps +5 ps ────── t+10 ps
공통 종료 t+10 ps: 도킹·routing·출력 조건 검사
```

세 연산의 실행 순서대로 소요 물리시간을 합산하지 않는다. 전체 물리시간 증가량은 **10 ps**이다. 외부 MC를 먼저 호출하더라도 그것은 동일 구간을 계산하는 연산 순서이다. 두 경로의 힘 결합이 guard 안에서 충분히 묶여 있는지와 splitting 오차는 별도 검증 대상이다.

독립 FMBD 그룹이 세 개라고 물리시계를 세 배 진행하지 않는다. `fmbd_steps`는 두 번의 공통 fine step을 세는 기록일 수 있으며, 물체별 연산량을 뜻하는 body-step과도 다르다.

## 9. 도킹 이후 relaxation과 강체화

### 9.1 200 ns 정책의 정확한 뜻

현재 도킹 시각을 t_d, 설정한 대기시간을 τ_r라 하자. 현재 정책에서 τ_r는 200 ns이고 기한은 다음과 같다.

$$
t_{\rm until}=t_d+\tau_r.
$$

그 결합이 속한 성분은 기한 전까지 FMBD에 남는다. 새로운 도킹이 성분에 추가되면 새 결합의 기한이 추가되므로 합쳐진 결합체는 마지막 도킹 이후의 최소 대기를 확보한다. 서로 독립인 성분의 기한은 독립적이다.

기한이 지났다는 이유만으로 즉시 MC로 보내지 않는다. 기존 결합의 거리·에너지 안정성 조건도 만족해야 한다. 반대로 200 ns가 모든 느린 모드의 평형 도달을 보증하는 것은 아니다. 각 모드의 이완시간과 관찰량의 자기상관시간이 다를 수 있다.

relaxation 시작·완료·취소 이벤트는 새로운 만남이나 새로운 도킹 수에 넣지 않는다. 대기 중 종료하면 기한을 물리시간으로 checkpoint에 저장해야 한다.

### 9.2 강체화가 생략하는 물리

강체 MC 동안 내부 모드·접합부의 상대 자세가 고정되므로 다음은 진행하지 않는다.

- 내부 굽힘/비틀림의 확산과 느린 구조 이완.
- 멀리 떨어진 같은 사슬의 양 끝이 내부 변형으로 가까워지는 과정.
- 강체화된 상태에서 접합부의 자발적 진동·해리 경로.

따라서 장시간 강체 MC를 한 결합체가 “같은 시간 동안 유연체로 평형 샘플링했다”고 할 수 없다. 특히 고리 닫힘, 재배열, 해리율을 연구할 때는 중요한 모델 편향이다.

현재 code는 동일 클러스터의 자유 포트가 실제로 가까워졌을 때 닫힘을 무조건 금지하지는 않는다. 하지만 이미 열린 사슬이 강체화됐다면 전체 병진·회전만으로 내부 양 끝 거리가 줄어들지 않는다. 닫힘의 기하학적 가능성과, 그 자세에 도달할 자유도를 알고리즘이 남겨 두었는지는 다른 질문이다.

### 9.3 등록 결합의 해제

FMBD에서 물리적으로 멀어진 기존 계면은 release 조건을 만족하면 bookkeeping bond를 제거한다. 현재 campaign은 관련 6개 대응 거리가 모두 8 nm보다 큰 상태가 10 ns 지속됐는지 검사한다. 한 노드가 잠깐 거리 기준을 넘었다는 사실만으로 계면이 완전히 해리했다고 해석하지 않는다.

## 10. GPU 가속의 의미와 검증

### 10.1 물리 모델 변경과 구현 가속을 구분한다

GPU 상주 MC 패킷, 에너지/최소거리 캐시, sparse neighbor list, 배치 force 평가와 비동기 DCD 게시의 목적은 host 호출·전송·반복 계산을 줄이는 것이다. 목표는 같은 수식을 더 적은 연산으로 실행하는 것이다.

다만 난수 생성 묶음이 바뀌면 같은 seed라도 개별 궤적이 비트 단위로 같지 않을 수 있다. 이 경우 같은 난수 tape를 공급한 회귀와 분포 검증을 구분한다. packet 크기, body 순서, CuPy/CUDA 버전도 재현성에 영향을 줄 수 있다.

멀리 있는 두 이동을 동시에 수락하려면 원래와 제안 위치의 모든 조합에서 상호작용이 없음을 보증해야 한다. 단순히 “현재 멀다”만 검사하면 두 물체가 동시에 가까워지는 경우를 빠뜨린다. 현재 resident 경로는 old/trial 네 조합과 노드 변위 경계를 이용해 무상호작용 이동을 분리하고, 나머지는 순차 에너지 MH로 처리한다.

### 10.2 무엇을 검증해야 하는가

| 질문 | 적절한 검사 |
| --- | --- |
| 힘과 에너지가 일치하는가 | 병진·회전 유한차분, switch·cutoff·PBC·제외쌍 포함 |
| 확산이 맞는가 | 무력 단량체/클러스터의 평균제곱변위·회전 상관·TR 공분산 |
| FPT가 맞는가 | 생존확률 S(t), 평균 탈출시간, 구 표면 방향, nonwinner no-passage 분포 |
| MC가 수렴하는가 | 간격을 줄인 평형 분포와 first-encounter/docking 통계 |
| 전환이 일관적인가 | q/R/c 연속성, 경계 횡단, 공통 시계, 그룹 합류/이탈 |
| 강체화가 관찰량을 바꾸는가 | relaxation 길이·유연체 유지 정책에 대한 민감도 |
| 재시작이 연속적인가 | 상태·점유·기한·물리시계·난수 상태/호출 기록 |
| 실제로 빨라졌는가 | 같은 모델·동일 물리구간의 전체 wall time |

함수별 inclusive 시간은 부모 호출 안의 자식 시간을 포함하므로 단순 합산하지 않는다. MC가 빨라져도 FMBD에 오래 머무는 궤적이면 진행한 전체 물리시간이 적을 수 있다. 농도·클러스터 수·초기배치·접촉 횟수가 달라진 단일 실행들로 전체 가속 배율이나 농도별 조립 확률을 단정하지 않는다.

### 10.3 종료와 저장

`end_us`는 절대 물리 종료시각이며 재개 시 추가 시간으로 해석하지 않는다. wall-time 종료는 계산 자원이 끝난 것이지 포획 실패나 물리 목표 완료가 아니다.

한 공통 구간의 MC만 끝나고 FMBD 도중 오류가 나면 상태와 시계가 부분적으로 어긋날 수 있다. 현재 coordinator는 그런 상태를 정상 restart로 덮어쓰지 않고 마지막 일관된 checkpoint를 보존한다. progress의 `running` 값만으로 프로세스 생존을 판단하지 않으며 finish/error와 실제 파일·세션 상태를 확인한다.

## 11. 복습 문제와 짧은 해설

**문제 1.** 같은 보호반경에서 병진 확산계수가 절반인 클러스터의 평균 FPT는?

답: 평균 탈출시간은 확산계수에 반비례하므로 두 배이다. 큰 클러스터는 느리게 확산하지만 한 사건당 진행하는 물리시간은 더 길 수 있다.

**문제 2.** nonwinner를 Gaussian으로 뽑아 구 밖이면 다시 뽑으면 no-passage 분포인가?

답: 아니다. 마지막 위치만 구 안에 있다는 조건과 전체 경로가 아직 경계를 만나지 않았다는 조건은 다르다. killed heat kernel이 필요하다.

**문제 3.** 10 ps MC에서 수락률이 0.7이면 물리시간을 7 ps만 진행해야 하는가?

답: 현재 알고리즘에서는 아니다. 거절도 10 ps 동안 이동하지 않은 경로로 처리한다. 임의 수락률 보정은 다른 동역학 모델이다.

**문제 4.** MC 제안에 힘 drift를 더하고 기존의 에너지 차이만 이용하는 Metropolis 수락식을 그대로 써도 되는가?

답: 일반적으로 안 된다. 제안이 비대칭이 되어 forward/reverse 제안밀도비가 필요하다. 단순 추가는 drift를 중복 반영할 수 있다.

**문제 5.** 길이 두 배의 이합체에 단량체의 회전 확산을 절반으로 적용하면 충분한가?

답: 아니다. 회전축에서 각 물체 중심까지 거리의 제곱에 비례하는 병진 저항 기여가 생긴다. 전체 6×6 저항을 공통 원점에서 조립한다.

**문제 6.** 원거리에서 full 6×6 확산을 그대로 FPT에 쓴다고 말할 수 있는가?

답: 현재 campaign은 아니다. 병진 확산은 병진 블록 trace의 3분의 1로 등방화하고 회전을 따로 전파한다. 구 FPT 자체의 정확성과 caller의 등방화 근사를 구분한다.

**문제 7.** MC 10 ps와 독립 FMBD 그룹 두 개의 2×5 ps를 계산하면 총 30 ps인가?

답: 전체는 10 ps이다. 모든 그룹이 같은 물리 구간을 계산한다. 연산량은 늘지만 물리시간을 합산하지 않는다.

**문제 8.** 도킹 후 200 ns가 지났으면 평형인가?

답: 보장되지 않는다. 최소 유연체 대기 정책일 뿐이다. 느린 굽힘·비틀림, 형상 자기상관, 에너지/거리 분포의 안정성을 별도로 봐야 한다.

**문제 9.** 100 ms 실행에서 사슬이 닫히지 않았으면 열역학적으로 원형이 불가능한가?

답: 아니다. 사슬이 실제로 유연했던 시간, 강체화 정책, 말단 간격·방향, 도킹 조건, 장벽과 샘플 수를 먼저 확인해야 한다.

**문제 10.** 강한 장거리 사용자 힘을 정의하고 `interaction_range_nm=6`으로 선언하면 빨라지는가?

답: 범위 밖의 힘·에너지가 실제로 0이 아니라면 잘못된 선언이다. 일반 경로는 범위가 불명확하거나 force-only인 상호작용의 관련 몸체를 FMBD에 유지한다.

## 12. 코드·기존 문서·참고 자료

아래 링크는 이 문서가 있는 `docs/study`를 기준으로 한다. 메서드 이름으로 검색하면 구현과 수식을 연결해 읽을 수 있다.

| 공부 내용 | 현재 코드/문서 |
| --- | --- |
| 전체 API와 설정 | [assembly.md](../assembly.md), [config.py](../../src/FMBD/assembly/config.py) |
| 일반 Torch routing·MC·공통 시계 | [simulation.py](../../src/FMBD/assembly/simulation.py): `_route`, `_advance_mc`, `_step_impl` |
| 클러스터 저항·이동도 중심 | [state.py](../../src/FMBD/assembly/state.py): `make_cluster` |
| 사용자 에너지·힘 계약 | [potentials.py](../../src/FMBD/assembly/potentials.py) |
| 프리셋 기본값과 공개 facade | [campaign.py](../../src/FMBD/assembly/campaign.py) |
| 실험 routing·FPT·FMBD·도킹 | [campaign assembly.py](../../src/FMBD/assembly/backends/cupy_legacy/assembly.py): `route`, `advance_far`, `build_fmbd`, `detect_docking` |
| 보호반경 | [fpt_screen.py](../../src/FMBD/assembly/backends/cupy_legacy/fpt_screen.py) |
| 구 FPT 수학과 조건부 분포 | [fpt_kernel.py](../../src/FMBD/assembly/backends/cupy_legacy/fpt_kernel.py), [resident_fpt.py](../../src/FMBD/assembly/backends/cupy_legacy/resident_fpt.py) |
| GPU 원거리 회전 정책 | [resident_far.py](../../src/FMBD/assembly/backends/cupy_legacy/resident_far.py) |
| BUFFER | [resident_buffer.py](../../src/FMBD/assembly/backends/cupy_legacy/resident_buffer.py) |
| 일반 클러스터 상주 MC | [resident_cluster_mc.py](../../src/FMBD/assembly/backends/cupy_legacy/resident_cluster_mc.py) |
| 보정 퍼텐셜·도킹 숫자 | [custom_potential.py](../../src/FMBD/assembly/backends/cupy_legacy/custom_potential.py), [defaults.py](../../src/FMBD/assembly/backends/cupy_legacy/defaults.py) |
| native checkpoint | [restart.py](../../src/FMBD/assembly/restart.py), [재시작 안내](../restart.md) |

`backends/cupy_legacy`는 현 campaign을 보존한 패키지 내부 호환 경로이다. 패키지의 옛 독립 runtime인 `FMBD.legacy_numpy_cupy`와 이름이 비슷해도 같은 역할의 모듈이 아니다.

학습에 도움이 되는 원 논문은 다음과 같다. 논문의 방법 전체가 이 코드에 그대로 구현됐다는 뜻은 아니다.

- Metropolis 등, *Equation of State Calculations by Fast Computing Machines* (1953): [DOI](https://doi.org/10.1063/1.1699114). 에너지 수락·거절의 출발점.
- Hastings, *Monte Carlo sampling methods using Markov chains and their applications* (1970): [DOI](https://doi.org/10.1093/biomet/57.1.97). 비대칭 제안의 밀도비.
- Ermak–McCammon, *Brownian dynamics with hydrodynamic interactions* (1978): [DOI](https://doi.org/10.1063/1.436761). 이동도·열적 잡음을 갖는 Brownian dynamics.
- Donev 등, *A First-Passage Kinetic Monte Carlo algorithm for complex diffusion–reaction systems* (2010): [DOI](https://doi.org/10.1016/j.jcp.2009.12.038). 보호영역·사건 구동 확산의 원리와 더 일반적인 FPKMC 맥락.

**최종 자기 점검.** “어떤 자유도를 고정했는가?”, “어떤 영역에서 힘이 정확히 0인가?”, “제안과 수락식의 전제는 무엇인가?”, “누구의 시간이 얼마나 흘렀는가?”를 매 단계 설명할 수 있으면 현재 어셈블리 알고리즘의 핵심을 이해한 것이다.

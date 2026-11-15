# 물체 모델과 모드 축소

이 문서는 단일 물체의 기준 형상을 FMBD의 강체 pose와 내부 좌표로 복원하고, 노드 힘을 축소 좌표에 투영하는 과정을 설명한다. 수식은 현재 Torch runtime을 기준으로 한다. 여러 물체는 각각 이 모델을 가지며, 물체 사이 힘은 [상호작용 문서](interactions.md)의 규칙으로 더해진다.

## 1. 기준 형상과 NMA 기저

물체의 노드 수를 $N$, 내부 모드 수를 $m$이라 하자. 기준 평형 형상에서 노드 $a$의 위치와 방향은 $\mathbf X_a\in\mathbb R^3$, $\mathbf Q_{a0}\in SO(3)$이다. 기준 물체 좌표계에서의 작은 병진·회전 좌표를 노드 순서로 쌓으면

$$
\mathbf u=
\begin{bmatrix}
\mathbf u_{1,\mathrm{pos}}\\
\boldsymbol\theta_1\\
\vdots\\
\mathbf u_{N,\mathrm{pos}}\\
\boldsymbol\theta_N
\end{bmatrix}\in\mathbb R^{6N},
\qquad
\mathbf u\simeq\boldsymbol\Phi\mathbf q,
\qquad
\boldsymbol\Phi=
\begin{bmatrix}
\boldsymbol\Phi_{\mathrm{pos},1}\\
\boldsymbol\Phi_{\mathrm{rot},1}\\
\vdots\\
\boldsymbol\Phi_{\mathrm{pos},N}\\
\boldsymbol\Phi_{\mathrm{rot},N}
\end{bmatrix}\in\mathbb R^{6N\times m}.
$$

각 노드 블록 $\boldsymbol\Phi_{\mathrm{pos},a}$와 $\boldsymbol\Phi_{\mathrm{rot},a}$의 크기는 $3\times m$이다. 구현의 `phi`는 노드별 `[x, y, z, rx, ry, rz]` 순서를 사용하고, `phi_pos`, `phi_rot`는 그 병진·회전 부분이다.

PySNUPI는 평형점의 접선강성 $\mathbf K_0$와 질량·관성 행렬 $\mathbf M$으로 고유치 문제를 푼다.

$$
\mathbf K_0\boldsymbol\phi_i
=\lambda_i\mathbf M\boldsymbol\phi_i,
\qquad
\lambda_i=\omega_i^2,
\qquad
\boldsymbol\Phi^{\mathsf T}\mathbf M\boldsymbol\Phi=\mathbf I.
$$

자유 물체의 강체 운동 여섯 방향을 제외하고 선택한 양의 고유치의 변형 모드를 남긴다. 현재 PySNUPI `from_nma(...)`는 NMA 결과에서 이미 강체 모드가 제거된 물리 모드를 선택한다. 표준 exporter의 `contains_nma_rigid_modes=False`는 이 규약을 기록한다. FMBD의 전체 이동·회전이 별도 상태이므로 내부 기저에 같은 강체 방향을 다시 포함해서는 안 된다.

이상적인 질량 정규화 NMA 기저에서는

$$
\mathbf K
=\boldsymbol\Phi^{\mathsf T}\mathbf K_0\boldsymbol\Phi
=\operatorname{diag}(\lambda_1,\ldots,\lambda_m).
$$

현재 PySNUPI 표준 export도 이 대각 행렬을 저장한다. FMBD 자체는 일반적인 대칭 $m\times m$ 강성을 받을 수 있으므로, 다른 기저를 사용하면 강성이 대각일 필요는 없다. 모드 좌표의 단위와 크기는 기저의 정규화에 따라 달라지며, $\mathbf q$의 모든 성분을 nm로 해석해서는 안 된다.

## 2. 선택적인 residual 기저

생략된 자유도의 열적 변동을 근사하는 resPOD closure가 있으면 $p$개의 residual 좌표 $\mathbf z$와 기저 $\boldsymbol\Psi\in\mathbb R^{6N\times p}$를 추가한다.

$$
\mathbf u=\boldsymbol\Phi\mathbf q+\boldsymbol\Psi\mathbf z,
\qquad
\mathbf u_{a,\mathrm{pos}}
=\boldsymbol\Phi_{\mathrm{pos},a}\mathbf q
+\boldsymbol\Psi_{\mathrm{pos},a}\mathbf z,
\qquad
\boldsymbol\theta_a
=\boldsymbol\Phi_{\mathrm{rot},a}\mathbf q
+\boldsymbol\Psi_{\mathrm{rot},a}\mathbf z.
$$

구현에서는 $\boldsymbol\Psi$가 `respod_psi`, $\mathbf z$가 `BodyState.a`이다. 이는 남긴 NMA 모드에 대한 비선형 탄성 보정이 아니다. 현재 residual 좌표는 export된 OU 과정으로 갱신되며, 노드 힘에서 residual 일반화 힘을 투영하여 적분하는 구조가 아니다. residual 변동은 형상과 상호작용 힘에 영향을 주지만, 이로부터 residual 좌표로의 역학적 피드백을 자동으로 구성하지 않는다. 구체적인 갱신은 [Brownian dynamics 문서](brownian_dynamics.md)에 설명한다.

## 3. 유한 회전 형상 복원

전체 물체의 전역 이동과 회전을 $\mathbf c$, $\mathbf R$라 하면

$$
\boxed{
\mathbf y_a=\mathbf X_a
+\boldsymbol\Phi_{\mathrm{pos},a}\mathbf q
+\boldsymbol\Psi_{\mathrm{pos},a}\mathbf z,
\qquad
\mathbf x_a=\mathbf c+\mathbf R\mathbf y_a
}
$$

이고 노드 방향은

$$
\boxed{
\mathbf Q_a
=\mathbf R\operatorname{Exp}([\boldsymbol\theta_a]_\times)\mathbf Q_{a0}.
}
$$

closure가 없을 때 $\boldsymbol\Psi\mathbf z$ 항은 생략한다. `reconstruct(...)`는 내부 변형 `U`, 물체 좌표 `y`, 전역 상대 위치 `xrel`, 전역 위치 `x`, 내부 방향 `Qlocal`, 전역 방향 `Qglobal`을 한 번 계산하여 상호작용이 공유하도록 한다.

외적 행렬과 Rodrigues 공식은

$$
[\mathbf v]_\times=
\begin{bmatrix}
0&-v_3&v_2\\
v_3&0&-v_1\\
-v_2&v_1&0
\end{bmatrix},
\qquad
\operatorname{Exp}([\boldsymbol\theta]_\times)
=\mathbf I+\frac{\sin\theta}{\theta}[\boldsymbol\theta]_\times
+\frac{1-\cos\theta}{\theta^2}[\boldsymbol\theta]_\times^2,
\quad \theta=\|\boldsymbol\theta\|
$$

이다. $\theta=0$에서는 연속 극한을 사용한다. 회전 벡터를 모드로 선형 결합하더라도 복원된 방향은 $SO(3)$의 회전 행렬이다. 다만 내부 큰 변형에서의 탄성 에너지까지 원래 비선형 beam 모델과 일치하게 만드는 것은 아니다.

전체 회전은 물체 좌표계의 증분으로 갱신한다.

$$
\mathbf R^+=\mathbf R\operatorname{Exp}([\Delta\boldsymbol\theta_{\mathrm B}]_\times),
\qquad
\Delta\boldsymbol\theta_{\mathrm G}=\mathbf R\Delta\boldsymbol\theta_{\mathrm B}
$$

두 증분의 관계는 현재 자세에서의 접선 공간 관계이다. 이 규약을 내부 노드 방향의 $\operatorname{Exp}([\boldsymbol\theta_a]_\times)\mathbf Q_{a0}$와 혼동하면 안 된다. 내부 회전 벡터는 기준 물체 좌표계에서 방향의 왼쪽에 작용한다.

## 4. 가상일과 일반화 힘

노드 힘 $\mathbf f_a$와 노드 모멘트 $\mathbf m_a$는 전역 좌표계에서 주어진다. 모멘트는 방향 행렬의 미소 공간 회전 $\delta\boldsymbol\vartheta_{a,\mathrm G}$에 켤레이며, 가상일은

$$
\delta W
=\sum_{a=1}^{N}
\left(\mathbf f_a^{\mathsf T}\delta\mathbf x_a
+\mathbf m_a^{\mathsf T}\delta\boldsymbol\vartheta_{a,\mathrm G}\right).
$$

### 4.1 정확한 유한 회전 미분

내부 회전 벡터의 변분과 공간 회전 증분의 관계에는 지수 사상의 Jacobian이 필요하다. 다음 식으로 $\mathbf J_l$의 규약을 정의한다.

$$
\operatorname{Exp}([\boldsymbol\theta+\delta\boldsymbol\theta]_\times)
=\operatorname{Exp}([\mathbf J_l(\boldsymbol\theta)\delta\boldsymbol\theta]_\times)
\operatorname{Exp}([\boldsymbol\theta]_\times)
+O(\|\delta\boldsymbol\theta\|^2),
$$

$$
\mathbf J_l(\boldsymbol\theta)
=\mathbf I
+\frac{1-\cos\theta}{\theta^2}[\boldsymbol\theta]_\times
+\frac{\theta-\sin\theta}{\theta^3}[\boldsymbol\theta]_\times^2,
\qquad \mathbf J_l(\mathbf0)=\mathbf I.
$$

$\mathbf z$를 고정하고 $\delta\mathbf c$를 전역 병진 증분으로 사용하면 노드의 정확한 접선 사상은 다음 블록 행렬이다.

$$
\begin{bmatrix}
\delta\mathbf x_a\\
\delta\boldsymbol\vartheta_{a,\mathrm G}
\end{bmatrix}
=\underbrace{
\begin{bmatrix}
\mathbf I&-\mathbf R[\mathbf y_a]_\times&\mathbf R\boldsymbol\Phi_{\mathrm{pos},a}\\
\mathbf0&\mathbf R&\mathbf R\mathbf J_l(\boldsymbol\theta_a)\boldsymbol\Phi_{\mathrm{rot},a}
\end{bmatrix}}_{\mathbf J_a\in\mathbb R^{6\times(6+m)}}
\begin{bmatrix}
\delta\mathbf c\\
\delta\boldsymbol\theta_{\mathrm B}\\
\delta\mathbf q
\end{bmatrix}.
$$

따라서 일반화 힘은 $\sum_a\mathbf J_a^{\mathsf T}[\mathbf f_a^{\mathsf T}\ \mathbf m_a^{\mathsf T}]^{\mathsf T}$이다. 전역 합력과 $\mathbf c$에 대한 전역 합모멘트, 정확한 모드 힘은

$$
\mathbf F_{\mathrm G}=\sum_a\mathbf f_a,
\qquad
\boldsymbol\tau_{\mathrm G}
=\sum_a\left((\mathbf x_a-\mathbf c)\times\mathbf f_a+\mathbf m_a\right),
\qquad
\boldsymbol\tau_{\mathrm B}=\mathbf R^{\mathsf T}\boldsymbol\tau_{\mathrm G},
$$

$$
\boxed{
\mathbf g_q^{\mathrm{exact}}
=\sum_a\left[
\boldsymbol\Phi_{\mathrm{pos},a}^{\mathsf T}\mathbf R^{\mathsf T}\mathbf f_a
+\boldsymbol\Phi_{\mathrm{rot},a}^{\mathsf T}
\mathbf J_l(\boldsymbol\theta_a)^{\mathsf T}
\mathbf R^{\mathsf T}\mathbf m_a
\right].
}
$$

이 식에서 위치 기여는 선형 위치 복원에 대해 정확하다. 힘에 의한 전체 물체 모멘트에는 현재 변형을 포함한 $\mathbf x_a-\mathbf c$를 사용한다.

### 4.2 현재 runtime의 투영

현재 `project_nodal_wrench(...)`는 다음 식을 계산한다.

$$
\boxed{
\mathbf g_q^{\mathrm{runtime}}
=\sum_a\left[
\boldsymbol\Phi_{\mathrm{pos},a}^{\mathsf T}\mathbf R^{\mathsf T}\mathbf f_a
+\boldsymbol\Phi_{\mathrm{rot},a}^{\mathsf T}\mathbf R^{\mathsf T}\mathbf m_a
\right].
}
$$

이는 $\mathbf J_l(\boldsymbol\theta_a)\simeq\mathbf I$로 놓은 작은 내부 회전 근사이다. 노드 모멘트가 물리적인 공간 회전 증분에 켤레일 때, 유한 내부 회전에서 복원된 포텐셜의 정확한 모드 기울기라고 일반적으로 주장할 수 없다. $\mathbf J_l=\mathbf I+\tfrac12[\boldsymbol\theta]_\times+O(\theta^2)$이므로 생략된 모멘트 항은 일반적으로 내부 회전 크기의 일차 오차를 가진다. 노드 모멘트가 없으면 이 차이는 없고, 전체 합력과 합모멘트의 투영에는 이 근사가 들어가지 않는다.

`GeneralizedForce`는 $\mathbf F_{\mathrm G}$, $\boldsymbol\tau_{\mathrm G}$, $\mathbf g_q^{\mathrm{runtime}}$를 저장한다. 적분기는 강체 wrench를

$$
\mathbf w_{\mathrm B}
=\begin{bmatrix}
\mathbf R^{\mathsf T}&\mathbf0\\
\mathbf0&\mathbf R^{\mathsf T}
\end{bmatrix}
\begin{bmatrix}\mathbf F_{\mathrm G}\\\boldsymbol\tau_{\mathrm G}\end{bmatrix}
$$

로 변환한다. residual 기저 $\boldsymbol\Psi$에 대한 힘은 현재 투영 결과에 포함하지 않는다.

## 5. 선형 탄성과 선택적인 평균힘

대칭 축소 강성 $\mathbf K$에 대해 기본 탄성 모델은

$$
E_{\mathrm{el}}=\frac12\mathbf q^{\mathsf T}\mathbf K\mathbf q,
\qquad
\mathbf g_{\mathrm{el}}=-\mathbf K\mathbf q.
$$

기본 선형 구성에서 `Simulation.evaluate_forces(...)`는 이 복원력을 먼저 더하고 노드 힘의 투영 및 interaction이 직접 제공한 일반화 힘을 누적한다. 모드 총힘은

$$
\mathbf g_q
=-\mathbf K\mathbf q
+\mathbf g_{q,\mathrm{nodal}}
+\mathbf g_{q,\mathrm{direct}}
$$

이다. 내부 탄성은 물체 전체의 위치와 방향에 의존하지 않으므로 단독으로 전체 합력이나 합모멘트를 만들지 않는다. 같은 힘을 노드 wrench와 직접 일반화 힘 양쪽에 중복해서 넣어서는 안 된다.

artifact에 `r_pre_r`가 있으면 `BodyModel.modal_mean_force`로 읽는다. 적분기의 `internal_scheme="modal_mean_force"` 또는 `"meanforce_respod_ou"`에서만 이 고정 벡터 $\mathbf r_{\mathrm{pre}}$를 모드 힘에 더한다. 기본 `"nma"`에서는 사용하지 않는다.

$$
\mathbf g_q=-\mathbf K\mathbf q+\mathbf r_{\mathrm{pre}}+\mathbf g_{q,\mathrm{interaction}},
\qquad
E_{\mathrm{shift}}(\mathbf q)
=\frac12\mathbf q^{\mathsf T}\mathbf K\mathbf q
-\mathbf r_{\mathrm{pre}}^{\mathsf T}\mathbf q.
$$

무하중에서 $\mathbf K$가 양의 정부호이면 평형 평균은 $\mathbf K^{-1}\mathbf r_{\mathrm{pre}}$로 이동한다. $\mathbf r_{\mathrm{pre}}$는 상수 평균힘 보정이며, 변형에 따라 강성을 다시 조립하는 비선형 구성 법칙은 아니다. 기본 선형 모델의 `body.<name>.strain` 진단값은 순수한 $\tfrac12\mathbf q^{\mathsf T}\mathbf K\mathbf q$만 기록하므로, 위 평균힘 포텐셜을 포함한 전체 에너지로 해석해서는 안 된다.

### 5.1 선택적 비선형 FE 조립·투영

`Simulation(..., internal_force_model={"body_id": provider})`는 등록한 몸체에서
위의 $-\mathbf K\mathbf q$를 provider의 전체 내부 복원력으로 교체한다. 기본
선형 힘을 추가로 더하지 않는다. `PySNUPIFixedPairInternalForce`는 현재의
$\mathbf u=\boldsymbol\Phi\mathbf q$로 FE 형상을 복원하고 비선형 beam/ss 힘과
고정된 intrabody 정전기 페어의 힘을 조립한다. 내부 FE 모멘트에는 회전
Jacobian pullback을 적용해 기존 모드 좌표에 켤레인 힘을 얻는다. 이 처리는
외부 `Interaction`의 `project_nodal_wrench(...)` 투영을 교체하지 않는다.

시간 적분은 여전히 축소 좌표에서 수행한다. `scheme="euler_brownian"`과
`"midpoint_brownian"`은 시간 적분법이고, 비선형 내부력 등록은 별도의 구성
모델 선택이다. 현재 FE 경로는 `internal_scheme="nma"` 및 residual POD가 없는
모델을 사용한다. 모드 기저와 기준 형상의 이동도·잡음은 고정되며, 매 단계 전체
FE 자유도를 적분하거나 형상 의존 유체역학을 다시 조립하지 않는다.
실제 FE adapter는 일치하는 내부 에너지를 제공하지 않으므로, 선형 이차 에너지를
비선형 strain energy로 대체 기록하지 않는다. API와 고정 페어·재시작 조건은
[선택적 비선형 내부력](../nonlinear_internal_forces.md)에 정리되어 있다.

## 6. 기준 형상에서의 유체역학 축소

PySNUPI의 전처리는 기준 노드 위치에서 generalized RPY mobility $\boldsymbol{\mathcal M}_0\in\mathbb R^{6N\times6N}$를 계산한다. 이는 노드의 힘·모멘트를 병진·회전 속도로 사상하는 행렬이다. 질량 행렬 $\mathbf M$과는 다른 물리량이다. 마찰 행렬을 $\boldsymbol\Gamma_0=\boldsymbol{\mathcal M}_0^{-1}$라 하면

$$
\boxed{
\boldsymbol\Gamma
=\boldsymbol\Phi^{\mathsf T}\boldsymbol\Gamma_0\boldsymbol\Phi,
\qquad
\boldsymbol\mu=\boldsymbol\Gamma^{-1}.
}
$$

현재 exporter는 전체 $\boldsymbol\Gamma_0$를 명시적으로 만들지 않고 $\boldsymbol{\mathcal M}_0$에 대한 선형계 풀이로 이 투영을 계산한다. 마찰을 투영한 뒤 역행렬을 취하므로, 일반적으로 $\boldsymbol\mu\ne\boldsymbol\Phi^{\mathsf T}\boldsymbol{\mathcal M}_0\boldsymbol\Phi$이다.

기준 원점에 대한 강체 속도 기저의 노드 블록은

$$
\mathbf H_a=
\begin{bmatrix}
\mathbf I&-[\mathbf X_a]_\times\\
\mathbf0&\mathbf I
\end{bmatrix},
\qquad
\mathbf H=
\begin{bmatrix}\mathbf H_1\\\vdots\\\mathbf H_N\end{bmatrix},
\qquad
\mathbf Z_{\mathrm r}=\mathbf H^{\mathsf T}\boldsymbol\Gamma_0\mathbf H,
\qquad
\boldsymbol\mu_{\mathrm r}=\mathbf Z_{\mathrm r}^{-1}.
$$

현재 PySNUPI exporter의 `rigid_reference_center`는 물체 좌표계 원점 $\mathbf0$이다. runtime의 $\mathbf c$도 이 원점의 전역 위치이고, 합모멘트는 $\mathbf c$에 대해 계산한다. 기준 좌표 원점을 바꾸면 같은 수치의 강체 mobility를 그대로 재사용해서는 안 된다.

강체 mobility는 다음과 같은 완전한 $6\times6$ 행렬이다.

$$
\boldsymbol\mu_{\mathrm r}
=\begin{bmatrix}
\boldsymbol\mu_{\mathrm{tt}}&\boldsymbol\mu_{\mathrm{tr}}\\
\boldsymbol\mu_{\mathrm{rt}}&\boldsymbol\mu_{\mathrm{rr}}
\end{bmatrix},
\qquad
\begin{bmatrix}\mathbf v_{\mathrm B}\\\boldsymbol\omega_{\mathrm B}\end{bmatrix}
=\boldsymbol\mu_{\mathrm r}
\begin{bmatrix}\mathbf F_{\mathrm B}\\\boldsymbol\tau_{\mathrm B}\end{bmatrix}.
$$

비대각 블록 $\boldsymbol\mu_{\mathrm{tr}}=\boldsymbol\mu_{\mathrm{rt}}^{\mathsf T}$는 힘에 의한 회전과 모멘트에 의한 병진을 표현한다. 기준점의 선택에 따라 값이 달라지며, 현재 runtime은 이 블록들을 유지한다.

### 6.1 강체–모드 결합의 생략

같은 전처리로 강체와 모드를 함께 투영하면

$$
\begin{bmatrix}\mathbf H&\boldsymbol\Phi\end{bmatrix}^{\mathsf T}
\boldsymbol\Gamma_0
\begin{bmatrix}\mathbf H&\boldsymbol\Phi\end{bmatrix}
=
\begin{bmatrix}
\mathbf Z_{\mathrm r}&\mathbf C\\
\mathbf C^{\mathsf T}&\boldsymbol\Gamma
\end{bmatrix},
\qquad
\mathbf C=\mathbf H^{\mathsf T}\boldsymbol\Gamma_0\boldsymbol\Phi.
$$

PySNUPI는 $\mathbf C$를 `Gamma_rigid_modal`로 export하지만 `rigid_modal_coupling_used=False`로 표시한다. 현재 FMBD는 이 필드를 읽거나 결합 행렬을 역산하지 않고

$$
\boldsymbol\mu_{\mathrm{runtime}}
=\begin{bmatrix}
\mathbf Z_{\mathrm r}^{-1}&\mathbf0\\
\mathbf0&\boldsymbol\Gamma^{-1}
\end{bmatrix}
$$

을 사용한다. 따라서 이 근사는 일반적인 $\mathbf C\ne\mathbf0$의 경우 위 결합 마찰 행렬 전체의 역행렬과 다르다. 질량 내적에서 강체 모드와 내부 모드가 직교한다는 조건만으로 $\mathbf C=\mathbf0$가 보장되지는 않는다.

### 6.2 fluctuation–dissipation 인자

모드 열잡음의 export된 마찰 인자 $\mathbf S$와 좌표 잡음 인자 $\mathbf B_q$는

$$
\mathbf S\mathbf S^{\mathsf T}=2k_BT\boldsymbol\Gamma,
\qquad
\mathbf B_q=\boldsymbol\mu\mathbf S,
\qquad
\boxed{\mathbf B_q\mathbf B_q^{\mathsf T}=2k_BT\boldsymbol\mu}
$$

를 만족한다. 강체도 $\mathbf S_{\mathrm r}\mathbf S_{\mathrm r}^{\mathsf T}=2k_BT\mathbf Z_{\mathrm r}$를 사용한다. 온도는 이 잡음 인자에 이미 포함된다. `S`, `Bq`, `S_rigid`를 새 온도와 일관되게 바꾸지 않은 채 runtime 환경의 온도 값만 바꾸면 이 열잡음 공분산이 자동으로 갱신되지는 않는다. 수치 시간 적분과 전역 자세에 따른 열적 drift는 [Brownian dynamics 문서](brownian_dynamics.md)에 설명한다.

기준 형상에서 계산한 $\boldsymbol\Gamma$, $\boldsymbol\mu$, $\mathbf Z_{\mathrm r}$는 내부 변형에 따라 다시 계산하지 않는다. 전역 회전 시에는 물체 좌표계에서 사용하고 전역 변위를 회전시킨다. 여러 물체의 mobility는 기본적으로 물체별 블록으로 분리되므로, 두 물체가 가까워져도 유체를 통한 상호 속도 결합이나 lubrication 보정이 자동으로 추가되지는 않는다.

## 7. artifact와 모델의 적용 범위

표준 전처리 경로는 PySNUPI의 `from_nma(...)` → `build_fmbd_input(...)` → `save_fmbd_input(...)`이다. FMBD는 생성된 `snupy.mor_fmbd_input` 형식의 `FMBD_data.pkl`을 `BodyModel.from_fmbd_data(...)`로 읽으며, 기본 선형 runtime은 PySNUPI를 import하지 않는다. 선택적 `PySNUPIFixedPairInternalForce`를 구성할 때는 PySNUPI·CuPy·SciPy와 대응하는 static reference가 필요하다. 이후 `BodyModel.save(...)`와 `load(...)`로 FMBD 자체의 versioned `fmbd.body_rom` 형식을 사용할 수 있다.

`from_legacy_mor_data(...)`는 기존 데이터용 호환 경로이다. 기본적으로 선두 여섯 모드의 강성이 강체 모드에 해당하는 작은 값인지 확인한 뒤 제거하며, 표준 export의 명시적인 강체 모드 분리와 같은 절차라고 가정해서는 안 된다.

| 선택 또는 근사 | 줄이거나 표현하는 것 | 남는 제한 |
| --- | --- | --- |
| 내부 모드 수 $m$ | 선택된 변형 공간 | 기저 밖의 국소 변형은 직접 표현하지 못함 |
| 고정 선형 강성 $\mathbf K$ | 기준 평형 주변의 복원력 | 큰 내부 변형의 강성 변화와 비선형 모드 결합은 포함하지 않음 |
| 선택적 비선형 FE 조립·투영 | 현재 변형의 비선형 내부 복원력 | 고정 모드 기저·정전기 페어 영역·기준 이동도 유지, 전체 FE 자유도 적분은 아님 |
| 유한 전체 회전 $\mathbf R$ | 큰 전역 회전 | 내부 선형 탄성의 정확도를 확장하지는 않음 |
| resPOD-OU | export 자료로 보정한 생략 자유도의 변동 | 상호작용 하중에 대한 residual 역학을 자동으로 풀지 않음 |
| 기준 형상의 유체역학 | 물체 내부의 기준 RPY 효과와 강체 병진–회전 결합 | 형상 의존 재계산, 강체–모드 결합, 물체 사이 HI는 생략 |

전체 beam 모델에서 얻은 모드를 사용한다는 사실만으로 기본 선형 구성 관계가 비선형이 되지는 않는다. 선택적 FE provider는 비선형 힘을 조립하지만, 시간 적분은 여전히 선택된 모드 좌표에서 수행한다. 모드 수에 따른 수렴과 구성 관계의 오차를 각각 판단해야 한다. 또한 단일 물체의 전처리에 포함된 정전기 등의 강성 기여는 이미 $\mathbf K$에 들어 있을 수 있으므로, 동일한 내부 기여를 runtime interaction으로 다시 넣을 때는 중복 계산 여부를 확인해야 한다. FE provider가 내부 정전기 힘을 포함할 때도 같은 내부 기여를 별도의 interaction으로 다시 넣지 않는다.

## 구현 연결

| 역할 | 코드 |
| --- | --- |
| 모델·상태·artifact 로딩 | [core/body.py](../../src/FMBD/core/body.py) |
| 형상과 방향 복원 | [core/reconstruction.py](../../src/FMBD/core/reconstruction.py) |
| 노드 wrench 투영 | [core/projection.py](../../src/FMBD/core/projection.py) |
| 선형 복원력·에너지 | [core/elasticity.py](../../src/FMBD/core/elasticity.py) |
| 선택적 비선형 FE 내부력 | [constitutive/pysnupi.py](../../src/FMBD/constitutive/pysnupi.py), [사용 안내](../nonlinear_internal_forces.md) |
| 힘의 조립 | [simulation.py](../../src/FMBD/simulation.py) |
| PySNUPI 모드 선택 | [rom/modal.py](https://github.com/AISDL-JHK/PySNUPI/blob/main/pysnupi/rom/modal.py) |
| PySNUPI 유체역학 투영 | [rom/hydrodynamics.py](https://github.com/AISDL-JHK/PySNUPI/blob/main/pysnupi/rom/hydrodynamics.py) |
| PySNUPI FMBD export | [rom/fmbd.py](https://github.com/AISDL-JHK/PySNUPI/blob/main/pysnupi/rom/fmbd.py) |

[이론 문서 목차](README.md) · [Brownian dynamics와 시간 적분](brownian_dynamics.md) · [상호작용](interactions.md)

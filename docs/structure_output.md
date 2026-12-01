# 기본 구조 출력: coarse mmCIF·PSF·VMD

FMBD 0.3부터 기본 구조 형식은 **mmCIF**이다. 각 `atom_site` 레코드는
원자 복원 없이 FE 절점 하나를 담는다. PSF는 VMD용 연결 topology이며
기존 DCD는 native nm 좌표 궤적으로 유지한다. 출력 변경은 힘·모드·이동도·잡음·적분·저장 간격을 바꾸지 않는다.

## API와 기본 파일

```python
from FMBD import MMCIFTopologyWriter, DCDTrajectoryWriter, InterBodyBond

observers = [
    MMCIFTopologyWriter("output/system.cif", inter_body_bonds=[
        InterBodyBond("a", 10, "b", 20),
    ]),
    DCDTrajectoryWriter("output/trajectory.dcd", every=500),
]
```

mmCIF writer는 초기화 시 `.cif`, 같은 이름의 `.psf`, `load_vmd.tcl`을 쓴다.
`Simulation(..., output_dir="output")`는 구조 writer를 따로 등록하지 않았을 때
`system.cif` writer를 자동 등록한다. 궤적 기록에는 기존처럼 DCD observer를 지정한다.
기본 구조 observer는 시작 시 한 번 기록한다. 일반 FMBD의 최종 스냅샷은 같은 writer를
최종 경로로 호출해 저장한다. 일반 조립 API와 현재 GPU campaign은 초기·최종 구조를
각각 `system.cif`/`system.psf`, `final_structure.cif`/`final_structure.psf`로 자동 저장한다.
별도로 지정한 PDB/PSF/mmCIF observer가 있으면 일반 `Simulation`은 중복 등록하지 않는다.

## 단위와 순서

- 내부 상태, 기존 PDB·NPZ·DCD의 기본 좌표: **nm**.
- mmCIF `Cartn_x/y/z`와 `_cell.length_a/b/c`: 표준 **Å**, native nm 값의 10배.
- 레코드 순서: body 등록 순서, 그 안의 FE node 순서. DCD와 같은 순서이다.
- mmCIF atom-site 번호와 PSF bond 참조: 1-based. 스크립트의 node index: 0-based.
- body 번호: 기본 0-based 등록 순서. `body_ids` 전체 매핑으로 부분 집합의 원래 번호를 보존한다.

mmCIF의 body ID에는 PDB의 4자리 SEGID 제한이 없다. PSF companion을 만드는 경우
VMD NAMD reader의 7문자 segment label 용량을 검증한다. 더 긴 번호에는
`psf_companion=False`로 mmCIF만 쓸 수 있다. SNUPY의 residue/base 표기와 helix 번호는
`atom_site` 및 `_fmbd_node`에 보존하고, body 이름·node 범위와 FE 연결은
`_fmbd_body`, `_fmbd_bond`에 저장한다.

PSF는 node order와 FE beam/crossover 및 명시한 `InterBodyBond`를 보존한다.
질량 1·전하 0은 viewer용 placeholder이다. 실제 동역학은 BodyModel의 연산자와
등록한 퍼텐셜을 사용하며 PSF를 물리 입력으로 읽지 않는다.

## VMD

Tk Console에서 다음을 실행한다.

```tcl
source /path/to/output/load_vmd.tcl
fmbd_load /path/to/output initial 1 nm
```

인자는 출력 디렉토리, `initial`/`final`, 궤적 로드 `1`/`0`, 표시 단위
`nm`/`angstrom`이다. 로더는 PSF + mmCIF(`pdbx` reader) + DCD를 읽고,
좌표와 주기 박스를 함께 환산하며 중복 초기 프레임을 제거한다.
`segid 26`은 27번째 body이다. FE 연결선은 PSF에서 읽고 거리 기반 bond guessing은 끈다.
최종 구조만 보려면 `fmbd_load /path/to/output final 0 nm`를 쓴다.
최종 PSF에는 최종 확정 결합선이 들어가지만, 과거 프레임의 결합 사건이 자동 애니메이션되는 것은 아니다.

## 호환 출력과 이전 파일

`PDBTopologyWriter`는 명시적으로 선택할 수 있고 기존 numeric SEGID와 nm 동작을 유지한다.
표준 99,999 node 범위를 넘으면 필드가 넘쳐 잘못된 파일을 만드는 대신 mmCIF 사용을 안내한다.
PDBx/mmCIF에는 그 5자리 serial 제한이 없다. 이미 생성한 파일·체크포인트를 자동 변환하지 않는다.
독립 보관 API인 `FMBD.legacy_numpy_cupy`는 기존 convention을 유지한다.

현재 실행용 `FMBD.assembly.CampaignAssemblySimulation`의 새 출력은 mmCIF/PSF로 전환했다.
이 변경으로 기존 checkpoint의 q/R/c·물리시계·시드·도킹 정책을 수정하지 않는다.

형식 근거: [wwPDB FAQ](https://mmcif.wwpdb.org/docs/faqs/pdbx-mmcif-faq-general.html),
[VMD pdbx](https://www.ks.uiuc.edu/Research/vmd/plugins/doxygen/pdbxplugin_8C-source.html),
[VMD PSF](https://www.ks.uiuc.edu/Research/vmd/plugins/doxygen/psfplugin_8c-source.html).

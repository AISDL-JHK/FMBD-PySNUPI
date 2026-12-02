"""SHA256 of source snapshots used for this optional compatibility backend.

SOURCE_SHA256 and ARCHIVED_CUDA_CONSTANT_SHA256 retain the pre-extraction lineage.
CUDA_CONSTANT_SHA256 versions the current generalized-port/compact-list kernels.
The FPT survival/conditional kernels and finite-support potential formulas are unchanged.
"""

SOURCE_SHA256 = {'batched_mc.py': '11b7eba0cd3e95ac1eaaf213482fb12d0bd1405ccb1a00d70e0b0ccff806ff23', 'compact_rng.py': 'd6357ba91d14e2cc7b1e6be6e30124dd7bd87669f3cbe073a5620fc78812a0e6', 'custom_potential.py': '769597f126b4dbc54e2f535cd0ed3d0c8675afcf012cfc28de6785f7654443a9', 'fpt_screen.py': '0b073c81c9d46c31a8a7d99f15baa4024988bc46b3f7cf3328ab944b3fb03336', 'gpu_neighbor_list.py': 'b33ef4e6bcde3d03ac9c01dd0c5883e0189dd39ed9a652dd0dc29064aa3ee0d1', 'gpu_pair_energy.py': 'c4dcc746cb74bf1aa582fcdb30cb468eeddce09fd913068c552a17ed99e8cc96', 'resident_cluster_mc.py': 'f64fef2f0730338ee513b0f93ca1f3a2ab476a8427947f378ebe571667756579', 'energy_kernel.py': '6d8dbd5e88e208d1bceca05c707d7ba15cfc17b1ad8249e6bee1a42f39a88910', 'fpt_kernel.py': '51bf8b301f82fae923ba4e3ff0f33adcdeb37001ffbc5d4fd12e2f1d224df99f', 'resident_dmc.py': 'f810c70b5c47a0d05f8763162cce22e0569df50745afc4d6addfb9ece24d4971', 'resident_buffer.py': 'd74ae831af2b44a591f2a3053e877a9adfd4f5f801e1601008c1953b7b094d31', 'resident_far.py': 'af697f8abc23e04938beee1cfd28de924aee2049fc70950b4c6daa5ab3fd41cd', 'resident_fpt.py': '108780d88f152902d16cb33521a689d08a99fb1239bc52dba767add4f1a45c13', 'resident_search.py': '51ff526358f5b907ae4888ced4f4b4ed1d6dc9e9d2d79cefd5fa89bfc2b9ac1f', 'assembly.py': '2b46d03017ffe4680c231196a38585b4baf3b9e53d3d00747bf9bb717b2272b5', 'run_with_timings.py': '5302cc5b0eea4e3a3f18872f4d66bddb3f41348a3075fb3ccc9133ab246e7c27'}

ARCHIVED_CUDA_CONSTANT_SHA256 = {'assembly.py': {'POSE_CUDA': '171c0b2394be5d71b6817d97846c7844eae026be2b86e90f5fd33a72226460a6'}, 'batched_mc.py': {'MC_CUDA': '48bab38aa05b87d532e79361679b6be0d4f89ef4b69bf49a804b2871de7de5fe'}, 'fpt_screen.py': {'CUDA': '5197455054d6dc24255665344ca7d613e4e6adcc1e7689161211d45fa1578054'}, 'gpu_neighbor_list.py': {'CUDA': '3af5b7b2d67c5323e3ced5c123f8de1f7dd587f6bb775e6c192f1d71af1edc8c'}, 'gpu_pair_energy.py': {'CUDA': '58e4aa2b80a927966d930afdbebb36dbd95aa86e05b7bf237b64c21aa078aae7'}, 'resident_cluster_mc.py': {'CUDA': '5fac0d8834111eae80a0421c6d9aa051f2e48bd424a49e9a3a9154daffa450c9'}, 'resident_buffer.py': {'_CUDA': '26ed521562af283f39b8f46845bf6371e2d95b7391eafc73c7dda525a0b23e52'}, 'resident_dmc.py': {'CUDA': '01895f1d9603b905e7faaa38de246f09526a6a2340bdc4aaba98825aacd613db'}, 'resident_far.py': {'_ROTATION_CUDA': '178af65b764bcb500439c1808a5c842477115dacb981918b0026aea7b03ae131'}, 'resident_fpt.py': {'CUDA_SOURCE': '68a3f83646d430276858f5714994a3b4cbedf0ed2720ed1b596c34f5c3f5e322'}}


CUDA_CONSTANT_SHA256 = {'assembly.py': {'POSE_CUDA': '171c0b2394be5d71b6817d97846c7844eae026be2b86e90f5fd33a72226460a6'},
 'batched_mc.py': {'MC_CUDA': '48bab38aa05b87d532e79361679b6be0d4f89ef4b69bf49a804b2871de7de5fe'},
 'fpt_screen.py': {'CUDA': '5197455054d6dc24255665344ca7d613e4e6adcc1e7689161211d45fa1578054'},
 'gpu_neighbor_list.py': {'CUDA': '3af5b7b2d67c5323e3ced5c123f8de1f7dd587f6bb775e6c192f1d71af1edc8c',
                          'CELL_CUDA': '556b0277e264c9cf6b04c21281572075e397b2ef58c61d911ffc5db77923661d'},
 'gpu_pair_energy.py': {'CUDA': 'a81b53ac8e410efa9352af32b0f55322367d8470547a9915dfa92dd152f17109'},
 'mc_prefetch.py': {'PREDICT_CUDA': '0ea918fd08d2eef0dd77adc0aa120ab085c95a38cb4b040ea80a8e855e9d9e12'},
 'resident_buffer.py': {'_CUDA': '26ed521562af283f39b8f46845bf6371e2d95b7391eafc73c7dda525a0b23e52'},
 'resident_cluster_mc.py': {'CUDA': '4a60fc439a0d3493e90d475169cfcae832888913bd32a79b1c41a19535d6d637'},
 'resident_dmc.py': {'CUDA': '01895f1d9603b905e7faaa38de246f09526a6a2340bdc4aaba98825aacd613db'},
 'resident_far.py': {'_ROTATION_CUDA': '178af65b764bcb500439c1808a5c842477115dacb981918b0026aea7b03ae131'},
 'resident_fpt.py': {'CUDA_SOURCE': '68a3f83646d430276858f5714994a3b4cbedf0ed2720ed1b596c34f5c3f5e322'}}

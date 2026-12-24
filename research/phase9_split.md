# Phase 9 split: which molecules are for training, development and the one locked test

Fixed before the first training run on these molecules. Rule: top of `scripts/v9_data.py` (commit b6d7c34). Source: W4-11 subset of
https://github.com/grimme-lab/GMTKN55 at commit 8d485b37a1ca8837e395042671ca5ba4e0714691, CC-BY-4.0
(Karton, Daon, Martin, Chem. Phys. Lett. 510, 165 (2011); Goerigk et al., PCCP 19, 32184 (2017)).

Regenerate: `python scripts/v9_data.py split --src GMTKN55/W4-11`. That writes `data/w411/molecules.json` with all coordinates;
its sha256 is `80d45976a1999109dfbd777c3942977a08d2c7171f31a35a6e51e0771b4948a3`. Each entry below is
name:family:first 8 hex digits of the sha256 of the published `struc.xyz`. Family B has an Al, Si, P, S or Cl atom.

## train (39)
acetic:A:31b93c2b bef2:A:a53e0af2 bf:A:dfe15a2a bh3:A:78734a81 bn:A:9ad28123 c-hono:A:6355630b c-n2h2:A:438058a1 c2h2:A:4ee478cf c2h3f:A:a4a415d4 c2h4:A:6807b191 c2h5f:A:22d31fb7 c2h6:A:48bf51af cf2:A:62fabd49 cf4:A:110ace33 ch2-sing:A:c40873e6 ch2c:A:b16aaa95 ch2nh:A:896e7283 ch3f:A:18b88a3e ch4:A:98941df2 co:A:24110fc8 f2:A:f2cfc794 f2o:A:8a6636aa fccf:A:baff0659 h2o:A:d62219fd hccf:A:53992ae0 hcno:A:ee472115 hcof:A:3597ebfe hf:A:4fa5dd87 hnco:A:f059ce88 hno:A:6f2572f2 hocn:A:c6f3c2fe honc:A:12bbf119 hooh:A:56cb0b44 ketene:A:20bc86e0 n2:A:09dbfa22 nh3:A:b9728b6e oxirene:A:27ac2afa t-hono:A:c6c1fcfd t-n2h2:A:091a0c63

## dev (10), used to choose the recipe
acetaldehyde:A:4b836122 c-hcoh:A:21502b89 ch2f2:A:780d0051 ch3nh2:A:503cec48 co2:A:583ea1e2 h2co:A:c5b85660 n2o:A:b66e707f o3:A:82cabf29 oxirane:A:4d630245 t-hcoh:A:792ea226

## test (32), locked: no Hamiltonian is built and no energy computed before the test is registered
alf:B:8603ff3f allene:A:4c16a9e9 b2h6:A:39d1ba37 becl2:B:cdab909a bf3:A:61fc0ad3 bhf2:A:a0c60dea c2:A:7df4ddd0 ccl2:B:d969eeb1 cl2o:B:8a19a6ed clcn:B:2099dc5f clf:B:e6c53c38 cs:B:da4b303d dioxirane:A:1dbd9980 f2co:A:8acfb849 foof:A:7b287b8e formic:A:66063c9c glyoxal:A:79466170 hcn:A:a95ed854 hnc:A:bf029e2b hnnn:A:857928e2 hocl:B:9fc5ad26 hof:A:a5a065dd methanol:A:ac0acf89 n2h4:A:10a1639f nccn:A:7c44a65d nh2cl:B:0b23248c propyne:A:2a6c1aaf s2o:B:3c726fc7 s3:B:5fa6789c sio:B:8368f66b so2:B:b4618d32 so3:B:9490f953

## unused (17)
alcl alcl3 alf3 alh3 cl2 cs2 h2s hcl ocs p2 p4 ph3 s4-c2v si2h6 sif4 sih3f sih4, all family B, not used for anything

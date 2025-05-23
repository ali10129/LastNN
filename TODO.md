# My TODOs

- [x] check `CrossEntropyLoss` before continuing
  - the implementation is correct
  - It works but: we see $\infin$, when dealing with mulFP8 or mulFP16
- [x] look for alternatives for `CEL` such as *SparseMax*
  - [x] further test *SparseMax*
    - It works almost similar
- [ ] fix $\infin$ problem in `CEL` or probablily in *SparseMax*

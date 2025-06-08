# My TODOs

- [x] check `CrossEntropyLoss` before continuing
  - the implementation is correct
  - It works but: we see $\infin$, when dealing with mulFP8 or mulFP16
  
- [x] ~~look for alternatives for `CEL` such as *SparseMax*~~
  - [x] further test *SparseMax*
    - It works almost similar

- [ ] fix $\infin$ problem in `CEL` or probablily in *SparseMax*
  - [ ] `CEL` has some problems with large batch sizes (e.g., 128)
          but *SparseMax* works fine.  
          Also, *SparseMax* needs small `lr` values compared to `CEL`

  - [ ] **test to see what happens if we map $\infin \rightarrow 0$ inside `semiMul`**

- [x] implement `semiMAC8`
  - **remember that in `semiAdd()`: $\infin \rightarrow 0$**
  - ~~for now: `semiMAC8` is equal to `semiMul8`~~
  - [x] replace `__hadd()` with `semiAdd()` and test the effect
  - [x] ~~hadamart add for *W - dW* cause some problems~~

  - [x] ~~fix linear layer bugs and refactor all `iADD..`s~~
  - *for now: `semiMAC8` is equal to `semiMul8`*
    - [x] replace `__hadd()` with `semiAdd()` and test the effect
      - it almost works ✅, but I need to test:
        - with different **batch number** and **lr**
        - [ ] try to see why masked `__hadd` does not work!

- [ ] **make `semiMAC8` work on `DNN`**

- [ ] **adapt `semiMAC8` into `class Conv`**

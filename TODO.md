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

  - [x] ~~test to see what happens if we map $\infin \rightarrow 0$ inside `semiMul`~~
    - This doesn’t seem to work well --- I tested it for `Conv`, and the network stopped training, dropping to around 10% accuracy.
      - I suspect this happens because the weights stop updating.

- [x] implement `semiMAC8`
  - **remember that in `semiAdd()`: $\infin \rightarrow 0$**
  - ~~for now: `semiMAC8` is equal to `semiMul8`~~
  - [x] ~~hadamart add for *W - dW* cause some problems~~
  - [x] ~~fix linear layer bugs and refactor all `iADD..`s~~

  - ~~for now: `semiMAC8` is equal to `semiMul8`~~
    - [x] ~~replace `__hadd()` with `semiAdd()` and test the effect~~
      - it almost works ✅, but I need to test:
        - ~~with different **batch number** and **lr**~~
          - up to `B=128` it works fine with `lr=2^-4`, while `__hadd + __hadd00` with `lr=2^-4` gives **95%** accuracy, **Ours max accuracy is 83% so far**
          - It **surprisingly** trains while the Masked versions of `__hadd` does not work if we mask weight update as well
        - [x] ~~try to see why masked `__hadd` does not work!~~
          - I checked and the reason is during `W -= dW`, it losses accuracy to correctly update $W$ and that is why network fail to train.
          - I used two definition:
            1. `my__hadd`: when applying mask does **not work**  for `__hadd`
            2. `my__hadd00`: when applying mask **is okay** for `__hadd`

  - [ ] check for gradient vanishiong in first layers
    - [x] ~~check for `__hmul` instead of `semiMul`~~
      - not very good!
      - **`semiMul` is not the problem**

- [ ] **make `semiMAC8` work on `DNN`**
  - [ ] find a way or check for alternatives for `W -= dW` in `semiAdd`
  - [x] maybe zeroing result in `semiAdd` when `diff==0` is not the solution
    - **Yes changing helps**
  - [x] ~~increase layer sizes~~
    - got good necessarily

  - *Weight Normalization* at the end of batch or epoch **does not do anything!!!**
  - changing special case output (`ed1==0` or `ed2==0`) to something else didn't help.
  - [ ] go for gradient checks
  - [ ] isolate `W -= dW` in `semiAdd`
    - see which one holds or needs other mantisa --- other than `0x00`

  - [ ] check this interesting method!
    - see why `TILE_DIM` affects it
    - try to see if it works with other batch sizes and learning rates

  - I tried to separate **partial positives and negatives sum**:  
      But it didn't turn out well.  
      Maybe because at the end average becomes 0.  
      The only way it worked to just add these partials to *total* value directly, not together then *total*.

  - I tried add non-changing sums to separate register and accumulate at later:
    - inside the loop it worked not so well
    - outside the loop for later accumulation it didn't work

  - [x] ~~Implement most precise `semiAdd`:~~  
      didn't do that much

  - [ ] I separated `semiAdd` and `semiAdd00` definiton and realized:  
      `diff<5 ...` is matter for `semiAdd00` not `W-=dW`
    - [ ] check when separating for dot product and others

- [x] **adapt `semiMAC8` into `class Conv`**
  - [x] start testing with Conv
    - It does not look promising, specially with ReLU activation function
      - It goes to infinity
        - I tried to limit ReLU and it worked a little bit
    - Does not train most of the time
    - The **gradient problem** becomes **much more severe**.

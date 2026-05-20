# ROOT
Code for ICML 2026 paper &lt;Transport or Discard: Robust Unbalanced Optimal Transport for Cross-Domain Policy Adaptation>

The implementation is heavily based on  [OTDF repository]( https://github.com/dmksjfl/OTDF ).

* Source domain datasets have stored in './datasets' directory.
* Prepare your environments as required by OTDF, especially jax==0.4.9, jaxlib==0.4.9, ott-jax==0.4.5, jaxopt==0.8.3.
* Run the script `run_root.sh` to train and evaluate ROOT.
```bash
./run_root.sh
```

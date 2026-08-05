This is the plan for some restructuring of the EDRIXS code

# Module organization

## models.py
Contains what the user will usually call to define a particular problem. It has negligible computational overhead and provides infrastructure to describe the problem, with many calls to the rest of the EDRIXS Python interface. 
* `model_<>` where `<>` is currently `1v1c`, `2v1c`, `siam`, etc. --- setup problem


## solvers.py
Contains what the user will usually call to solve a particular problem. It should contain code that is independent of the method used to compute the spectra.
It is made up of functions
* `build_op` --- build a many body Hamiltonian
* `get_ops` --- generate set of initial and intermediate state Hamiltonians and operators
* `ed`--- compute low-energy eigenenergies and eigenvectors. 
* `xas` --- generate final spectra
* `rixs` --- generate final spectra

`ops`, `ed`, `xas`, and `rixs` orchestrate calls into specific solvers. `get_ops` will be called by `build_op` and belongs in solvers.py since it is highly useful for the user. We plan to implement `build_op`, `get_ops`, `ed`, `xas`, `rixs` as thin wrapper functions. 
 
## <>_backend.py
Where <>= `scipy`, `petsc`, `numpy` (a dense matrix implementation) etc. A series of different modules re-implementing the underlying methods for different backends. _Each_ of these needs to re-implement the following functions.
* FockBasis_<> --- Class describing a FockBasis
* `get_H_<>` --- Build many-body Hamiltonian from basis and single-particle Hamiltonian. 
* `ed_<>`--- obtain low-energy eigenenergies and eigenvectors. 
* `xas_<>`
* `rixs_<>`

All of these will call into some underlying backend, which will depend on a few parameters. For uniformity, we should pass these as a dictionary `backend_kws`. Both `solvers.py` and `<>_backend.py` will implement Krylov methods, so there's no need to signal this in function names. 

The approach currently in `manybody_operator_csr.py` is backend-specific, so this algorithm should appear in scipy_backend.py as get_H_scipy(). This is because the Hamiltonian building process requires careful optimization that will probably be backend-dependent. 

## fock_basis.py
The `class FockBasis` currently in `manybody_operator_csr.py` belongs in fock_basis.py. I think manybody_operator_csr.py should be removed entirely and `fock_basis.py` should be reverted to its original form in the main branch. 

## solver_helpers.py
This should contain stuff that is back in independent and typically not called by the user. As mentioned below, I want to jettison the stuff handling parallelization, which is currently in the file and retain only functions like `_expand_broadening`
  

# Scheme for a typical calculation

## 1. Problem definition
Define the problem by calling `setup_<>` where `<>` is currently `1v1c`, `2v1c`, `siam`

```
emat_i, umat_i, basis_i, emat_n, umat_n, basis_n, trans_mat = setup_1v1c(...)
```

where `(...)` Defines the problem at hand _independent_ of which backend (scipy, petsc, etc.) is going to be called. 
`emat` (`umat`) is the two(four)-fermion Hamiltonian in the single-particle basis. Suffixes `_i`, `_n` denote the initial and intermediate states. `basis` describes (but does not build) the basis. `trans_mat` contains the three x,y,z transition operators from the core to valence states again in the single-particle basis. 

## 2. Build operators in the many-body basis. 

```
hmat_i, hmat_n, trans_ops = ops(emat_i, umat_i, basis_i, emat_n, umat_n, basis_n, trans_mat,
        *, backend=`scipy`)
```
`hmat_i` (`hmat_n`) is a many-body Hamiltonian for the initial (intermediate) states. trans_ops includes the x,y,z components of the many body absorption operator. 

Also within solvers, we should have a wrapper function

```
H = get_H(emat, umat, basis, backend=backend)
```

`ops` would essentially amount to three calls into `get_H`. Under the hood, `get_H` would call
for example `get_H_scipy` from `scipy_backend.py`.

From here, the matrices will be either scipy sparse or petsc. I would suggest that, from here, the functions call out to the appropriate backend based on type checking the input. Other options would be requiring passing a string specifying the solver or requiring the user to switch to different function names.



`get_H` would call out to get_H_scipy in 

## 3. Ground State Diagonalization

```
eval_all, evec_all = ed(hmat_i, ...)
```

Obtain low-energy eigenvalues and eigenvectors. 

## 4. XAS 
Not many notes needed; other than that, this should take a list of different polarizations. 

## 5. RIXS
This should take a 1d array of incident energies and polarizations. Note that if we want to parallelize this, we can easily pass in `[one single energy]` and `[one single polarization tuple]`

# Testing
There are a few different things we want to achieve under the broad umbrella of "testing". Here, try to break down this with clarity of what we want to achieve and where it should live in the repo.  

It's been reasonably suggested that the tests folder lives in the root of the repository rather than under edrixs. 

## Unit tests
We should lean towards having simple fast unit tests for as functions as appropriate in the form `test_<module_name>` within the tests folder. These, of course, should execute in the CI. 

## Consistency tests
These run one small problem against each other within using different backends/methods in order to check the correctness of calculations. We plan for these to live in `tests/consistency_tests/<filename>.py`. These should be small enough to execute in CI. 

## Educational tests or examples 
In the current main branch, the only actual CI tests happening involve executing examples, which are primarily to inform users of how to use the software. Right now these live examples `examples`
It seems sensible to keep running some of the computationally inexpensive examples as tests in this way?

## Benchmarking
We probably want to run some tests of speed comparing to the old Fortran implementation to the new code. 

## Packaging
A suitable environment has been 
```
conda install     --channel conda-forge     --strict-channel-priority     "petsc=*=cuda12_complex_*"     "slepc=*=cuda12_complex_*"     petsc4py     slepc4py     mpi4py  
```

# Development plan
Work on the `petsc_edrixs` github branch. Raising PRs to `petsc_edrixs` as we have been doing. 

Do not invest heavily in restructuring functions that we anticipate being eventually deleted. Just mark them with a depreciation notice. 

At least in the short term, I think we need to remove parallelization currently done with `from concurrent.futures import ProcessPoolExecutor`. There are a few reasons I say this, but perhaps the main one is that I want to defer the decision of how to do the parallelization until later in our process.

This can be done by making functions like
`rixs_scipy` run with simple for loops, but then moving threading into the test if needed. I.e. we want to expose a function without threading to the user. 

Some notes for tests could be written here...

Any particular problem you see for typing? 
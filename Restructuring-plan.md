This is the plan for some restructuring of the EDRIXS code.

# Table of Contents

- [Module organization](#module-organization)
- [Scheme for a typical calculation](#scheme-for-a-typical-calculation)
- [Testing](#testing)
- [Development plan](#development-plan)

# Module organization

## models.py
Contains what the user will usually call to define a particular problem or model. It has negligible computational overhead and provides infrastructure to describe the problem, with many calls to the rest of the EDRIXS Python interface. The functions involved will be
* `model_<>` where `<>` is currently `1v1c`, `2v1c`, `siam`, etc. --- setup problem

We had initially used the term `setup` here, but that is arguably not a good choice given the widespread use of `setup` and `setup.py` for package installation. See 

## solvers.py
Contains what the user will usually call to solve a particular problem. It should contain code that is independent of the method used to compute the spectra.
It is made up of functions
* `build_op` --- build a many body Hamiltonian based on 
* `get_ops` --- generate set of initial and intermediate state Hamiltonians and photon operators
* `ed`--- compute low-energy eigenenergies and eigenvectors. 
* `xas` --- generate final spectra
* `rixs` --- generate final spectra

`get_ops`, `ed`, `xas`, and `rixs` orchestrate calls into specific solvers. `build_op` will be called by `get_ops` and belongs in solvers.py since it is highly useful for the user. We plan to implement `build_op`, `get_ops`, `ed`, `xas`, `rixs` as thin wrapper functions to call into the backend specific functions. 
 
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
Define the problem by calling `model_<>` where `<>` is currently `1v1c`, `2v1c`, `siam`

```
emat_i, umat_i, basis_i, emat_n, umat_n, basis_n, trans_mat = model_1v1c(...)
```

where `(...)` specifies the problem at hand _independent_ of which backend (scipy, petsc, etc.) is going to be called. 
`emat` (`umat`) is the two(four)-fermion Hamiltonian in the single-particle basis. Suffixes `_i`, `_n` denote the initial and intermediate states. `basis` describes (but does not build) the basis. `trans_mat` contains the three x,y,z transition operators from the core to valence states again in the single-particle basis. 

## 2. Prepare the operators in the many-body basis. 

```
hmat_i, hmat_n, trans_ops = get_ops(emat_i, umat_i, basis_i, emat_n, umat_n, basis_n, trans_mat,
        *, backend=`scipy`)
```
`hmat_i` (`hmat_n`) is a many-body Hamiltonian for the initial (intermediate) states. `trans_ops` includes the x,y,z components of the many body absorption operator. 

Also within solvers, we should have a wrapper function

```
H = build_op(emat, umat, basis, backend=backend)
```

`get_ops` would essentially amount to three calls into `build_op`. Under the hood, `build_op` would call
for example `build_op_scipy` from `scipy_backend.py`.

From here, the matrices will be either scipy sparse or petsc. I would suggest that, from here, the functions call out to the appropriate backend based on type checking the input. Other options would be requiring passing a string specifying the solver or requiring the user to switch to different function names.

## 3. Ground State Diagonalization

```
eval_all, evec_all = ed(hmat_i, num_gs=1, **solver_kws)
```

Obtain low-energy eigenvalues and eigenvectors. `num_gs` is the number of states. Rather than managing exact details of the diagonalization algorithm, I suggest exposing all the keyword arguments via `solver_kws` which just gets passed to the underlying solver. Within the specific solvers, we can either define our own defaults (which would be overwritten by `solver_kws` is these are passed in) or leave it to the package defaults. 

## 4. XAS 
Ixas = xas(eval_i, evec_i, hmat_n, trans_op, ominc, *,
    gamma_c=0.1, thin=1.0, phi=0.0, pol_type=None,
    temperature=1.0, scatter_axis=None, **solver_kws)

This should take a list of `ominc` and `pol_type` with a simple for loop and return a 2d array with shape `(len(ominc), len(pol_type))`. In performance in sensitive situations, higher-level code can parallelize multiple calls into this function. This level of the code we deliberately leave out to minimize complexity and maximize flexibility. 

`nkryl` is somewhat method-dependent and should be a solver keyword.

## 5. RIXS
Irixs = rixs(eval_i, evec_i, hmat_i, hmat_n, trans_op, ominc, eloss, *,
                      gamma_c=0.1, gamma_f=0.01, thin=1.0, thout=1.0, phi=0.0,
                      pol_type=None, temperature=1.0, scatter_axis=None,
                      **solver_kws):

This should take a 1d array of incident energies and polarizations equilvalent to what was done for `xas`.

Though I appreciate `skip_gs` was particularly convenient for what Marton has worked on recently, I see it as a somewhat specialist thing, so I would suggest leaving it out. 


# Testing
There are a few different things we want to achieve under the broad umbrella of "testing". Here, try to break down this with clarity of what we want to achieve and where it should live in the repo.  

It's been reasonably suggested that the tests folder lives in the root of the repository rather than under edrixs. 

## Unit tests
We should lean towards having simple fast unit tests for as functions as appropriate in the form `test_<module_name>` within the tests folder. These, of course, should execute in the CI. 

## Consistency tests
These run one small problem against each other within using different backends/methods in order to check the correctness of calculations. We plan for these to live in `tests/consistency_tests/<filename>.py`. These should be small enough to execute in CI. We can and should verify correctness without benchmarking against the Fortran. And actually, since the Fortran has a lot of lines and proven very difficult to inspect due to the complexity of the code and most people's limited knowledge of Fortran, it's perhaps a particularly good candidate for bugs. 

## Educational tests or examples 
In the current main branch, the only actual CI tests happening involve executing examples, which are primarily to inform users of how to use the software. Right now these live examples `examples`
It seems sensible to keep running some of the computationally inexpensive examples as tests in this way?

## Benchmarking
We probably want to run some tests of speed comparing to the old Fortran implementation to the new code. While there are many sensible options for how one might do this, I would suggest we just generate a new repository under the https://github.com/EDRIXS organization. This is because  we will probably want to store details about how the benchmarking was done, possibly to save prior results and to run old versions of EDRIXS, which include the Fortran, against new versions. 

## Packaging
A suitable methods for installing via conda has been identified:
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
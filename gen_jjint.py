from sympy.core.numbers import Integer, Rational
from typing import Any
from sympy.physics.wigner import clebsch_gordan
from sympy import symbols, Rational
# from fractions import Fraction
import numpy as np
# import h5py
import sys
import time
import math
import os
import csv
from tqdm import tqdm
from functools import lru_cache
# import matplotlib.pyplot as plt
import pandas as pd

###############################################################################################################
# This code generates
###############################################################################################################

############################################ User Input / Settings ############################################
# f1-(j,jz) basis calculated in DCore (must match correlated shell order)
ls_basis = [(-3, -1/2), (-2, -1/2), (-1, -1/2), (0, -1/2), (+1, -1/2), (+2, -1/2), (+3, -1/2),
            (-3, +1/2), (-2, +1/2), (-1, +1/2), (0, +1/2), (+1, +1/2), (+2, +1/2), (+3, +1/2)]

f1_basis = [(5/2, -5/2), (5/2, -3/2), (5/2, -1/2),
            (5/2, +5/2), (5/2, +3/2), (5/2, +1/2)]

jj_basis = [(5/2, -5/2), (5/2, -3/2), (5/2, -1/2), (5/2, +5/2), (5/2, +3/2), (5/2, +1/2), (7/2, -7/2), (7/2, -5/2), (7/2, -3/2),
            (7/2, -1/2), (7/2, +1/2), (7/2, +3/2), (7/2, +5/2), (7/2, +7/2)]

intall_basis = [(5/2, -5/2), (5/2, -3/2), (5/2, -1/2), (7/2, -7/2), (7/2, -5/2), (7/2, -3/2), (7/2, -1/2), (5/2, +5/2), (5/2, +3/2),
                (5/2, +1/2), (7/2, +7/2), (7/2, +5/2), (7/2, +3/2), (7/2, +1/2)]


# w, x : CEF parameters for determine the B40 and B60 parameters in ls-basis (eV unit)
w = 3.649e-4
# x = 0.607
# w = 1.134e-3
x = 0.62
# so : Spin-orbit coupling constant estimated from wannier band (eV unit)
so = 0.2

# F0, F2, F4, F6 : Slateer-Condon parameters which used in the generation Coulomb interaction data
# ※ If you use U and Fund's J_H in slater_uj, you should change from (U,J_H) to (F0, F2, F4, F6)
F0 = 6.6
F2 = 9.5356
F4 = 6.3712
F6 = 4.7136

intfile = "umat.in.npy"

# mode swith to local model(False) or material calculation(True) which include or not deduction of local Hamiltonian from hr.dat
mode_material = True

# file name of local Hamiltonian estimated form the wannier fitting (~_rem_hr.dat)
# ※ Need to match the orders of "~_rem_hr.dat" and "input basis order"
filename = "prcdcu4_rem_hr.dat"

# Wannier90 hr.dat 行: Rx Ry Rz orb1 orb2 Re Im のうち、R=(0,0,0) かつ
# orb1,orb2 ∈ hr_order の要素だけを抜き出し、len(hr_order)×len(hr_order) 行列に並べる
hr_order = [1, 2, 3, 49, 50, 51]

# hr_order = [1, 2, 3, 18, 19, 20]


# e_f = -9
e_f = -8.0
#########################################################################################################


@lru_cache(maxsize=None)
def cg(l1, l2, L, m1, m2, M):
    return clebsch_gordan(l1, l2, L, m1, m2, M)


# def flatten_basis_2body(basis):
#     # """ Generate flattened basis (j1, jz1, j2, jz2) corresponding to matrix flattening (row-major). """
#     return [(j1, jz1, j2, jz2) for (j1, jz1) in basis for (j2, jz2) in basis]


# def twobody_label(b):
#     # """ b = (j1,m1,j2,m2) → "(j1,m1;j2,m2)"  : need to save basis-labels in .csv file """
#     j1, m1, j2, m2 = b
#     return f"({j1},{m1};{j2},{m2})"


# def save_A_with_twobasis(filename, A, f1_twobasis, fn_twobasis):
#     # """ Save the generated A-matrix in .csv file (This function performed in 'gen_transmatrix') """
#     with open(filename, "w", newline="") as f:
#         writer = csv.writer(f)

#         # header（cols base-labels）
#         header = ["f1 \\ fn"] + [twobody_label(b) for b in fn_twobasis]
#         writer.writerow(header)

#         # rows data
#         for i, row_basis in enumerate(f1_twobasis):
#             row = [twobody_label(row_basis)]
#             # row += [f"{val.real:.8e}+{val.imag:.8e}j" for val in A[i]]
#             row += [f"{val.real:.8e}" for val in A[i]]
#             writer.writerow(row)

#     print(f"Saved transformation matrix A to '{filename}'")


# def calc_anihilation(n, j, m, l, ml2, s, sigma2, L, S, J, M):

#     ani = 0j
#     for ml1 in range(-l, l+1):
#         for sigma1 in (-Rational(1, 2), +Rational(1, 2)):
#             cg1 = cg(l, s, j, ml1, sigma1, m).doit()

#             if cg1.is_zero:
#                 continue

#             for ML in range(-L, L+1):
#                 cg2 = cg(l, l, L, ml2, ml1, ML).doit()

#                 if cg2.is_zero:
#                     continue

#                 for MS in range(-S, S+1):
#                     cg3 = cg(s, s, S, sigma2, sigma1, MS).doit()
#                     cg4 = cg(L, S, J, ML, MS, M).doit()

#                     ani += (cg1.conjugate() * cg2 * cg3 * cg4).evalf()

#     return (-1)**(n-1) * math.sqrt(n) * ani
#     # return (-1)**(n-1) * ani


# def gen_transmatrix(f1_basis,  n_ele):
#     # In this function, we calculate the transform matrix : A
#     # For example, from f1-electron system (l=3, s=1/2, j=5/2 and 7/2) to f2-electron system (L=5, S=1, J=4)
#     # A _mm'^MM' = Σ_{ml',ms'} |<f1:l ml' s ms'|f_jm|f2(LS) J M'>|^2
#     # <f1:l ml' s ms'|f_jm|f2(LS) J M'> = -sqrt(2)Σ_{ml,ms, ML, MS} <j m|l ml s ms> * <l ml' l ml|L ML> * <s ms' s ms|S MS> * <L ML S MS|J M> ← named cg1 〜 cg4

#     f1_basis_rational = [(Rational(int(2*j), 2), Rational(int(2*m), 2))
#                          for j, m in f1_basis]

#     print("Start to create the transformation matrix from fn_basis(J,M) to f1_basis(j,m) : A\n")
#     fn_label = ["La", "Ce", "Pr", "Nd", "Pm", "Sm", "Eu",
#                 "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb", "Lu"]
#     fn_l = [0, 3, 5, 6, 6, 5, 3, 0, 3, 5, 6, 6, 5, 3, 0]
#     fn_s = [0, Rational(1, 2), 1, Rational(3, 2), 2, Rational(5, 2), 3, Rational(
#         7, 2), 3, Rational(5, 2), 2, Rational(3, 2), 1, Rational(1, 2), 0]
#     fn_j = [0, Rational(5, 2), 4, Rational(9, 2), 4, Rational(5, 2), 0, Rational(
#         7, 2), 6, Rational(15, 2), 8, Rational(15, 2), 6, Rational(7, 2), 0]
#     fn_multiplet = [int(2*j + 1) for j in fn_j]

#     print("Target fn-atom =", fn_label[n_ele], ",  L-value =", Fraction(fn_l[n_ele]).limit_denominator(), ",  S-value =", Fraction(
#         fn_s[n_ele]).limit_denominator(), ",  J-value =", Fraction(fn_j[n_ele]).limit_denominator(), ",  Multiplet in J={fn_j[n_ele]} =", fn_multiplet[n_ele], "\n")


#     A=0
#     return A


def check_hermitian(A, name="Matrix"):
    tol = 1e-12
    if np.allclose(A, A.conj().T, atol=tol):
        print(f"{name} is Hermite\n")
        return True
    else:
        print(f"### {name} is not Hermite ###\n")
        diff_norm = np.linalg.norm(A - A.conj().T)
        print("Hermite error norm =", diff_norm)
        return False

# -------------------------------------------------- main fuction --------------------------------------------------


def main():
    out_dir = "out"
    os.makedirs(out_dir, exist_ok=True)
    path_out_log = os.path.join(out_dir, "out.log")
    path_pot_in = os.path.join(out_dir, "pot.in")
    path_jpot_in = os.path.join(out_dir, "jpot.in")
    path_umat_out = os.path.join(out_dir, "umat_out.npy")

    print("--------------------------------------- Input parameter information ---------------------------------------\n")
    print("----- jj-basis order (j, m) -----")
    print(f1_basis, "\n")
    if x < -1 or x > 1:
        print("### Error for the Invalid x value (-1 =< x =< 1) ###\n")

    B40 = w*x/15
    B60 = w*(1-abs(x))/180
    B40j = (11/7)*B40

    print("----- CEF parameter -----")
    print("w=", w, ", x=", x, ", B40=",
          f"{B40:.6f}", ", B60=", f"{B60:.6f}", "\n")

    print("-----  Spin-orbit coupling constant -----")
    print("ζ=", so, "\n")

    print("----- Slater-Condon parameter -----")
    print("F0=", f"{F0:.6f}", ", F2=", f"{F2:.6f}",
          ", F4=", f"{F4:.6f}", ", F6=", f"{F6:.6f}", "\n")

    E0 = F0 - (80/1225)*F2 - (12/441)*F4
    E1 = (120/1225)*F2 + (18/441)*F4
    E2 = (12/1225)*F2 - (1/441)*F4
    print("----- Racah parameter -----")
    print("E0=", f"{E0:.6f}", ", E1=", f"{E1:.6f}", ", E2=", f"{E2:.6f}", "\n")

    # Constract the CEF Hamiltonian in jj basis (Using only B40j parameter)
    Hcef = np.zeros((len(f1_basis), len(f1_basis)), dtype=complex)
    Hcef[[0, 3], [0, 3]] = 60
    Hcef[[1, 4], [1, 4]] = -180
    Hcef[[2, 5], [2, 5]] = 120
    Hcef[[4, 3, 1, 0], [0, 1, 3, 4]] = 60*np.sqrt(5)

    # print(np.round(Hcef.real, 6))
    # eigs, evecs = np.linalg.eig(Hcef)
    # print(eigs)

    I = np.eye(len(f1_basis))

    if mode_material:
        print("--------------------------------------- Read local Hamiltonian from hr.dat ---------------------------------------\n")
        n_hr = len(hr_order)
        if n_hr != len(f1_basis):
            raise ValueError(
                f"len(hr_order)={n_hr} と len(f1_basis)={len(f1_basis)} が一致しません。"
                " B40 推定用の Hr は f1_basis と同次元である必要があります。"
            )
        orb_to_i = {orb: idx for idx, orb in enumerate(hr_order)}
        Hr = np.zeros((n_hr, n_hr), dtype=complex)
        replace_hr_path = os.path.join(out_dir, "replace_hr.dat")

        with open(filename, "r") as fin, open(replace_hr_path, "w") as fout:
            for line in tqdm(
                fin,
                desc=f"hr.dat → Hr & replace_hr ({os.path.basename(filename)})",
                unit=" lines",
                mininterval=0.5,
            ):
                parts = line.split()
                if len(parts) != 7:
                    fout.write(line)
                    continue
                try:
                    Rx, Ry, Rz = map(int, parts[0:3])
                    o1, o2 = map(int, parts[3:5])
                    re, im = map(float, parts[5:7])
                except ValueError:
                    fout.write(line)
                    continue
                if (
                    Rx == 0
                    and Ry == 0
                    and Rz == 0
                    and o1 in orb_to_i
                    and o2 in orb_to_i
                ):
                    i, j = orb_to_i[o1], orb_to_i[o2]
                    Hr[i, j] = re + 1j * im
                    fout.write(f"{Rx} {Ry} {Rz}  {o1} {o2}  0.0 0.0\n")
                else:
                    fout.write(line)

        print(f"replace_hr.dat を生成しました: {replace_hr_path}\n")

        check_hermitian(Hr, "Hr")

        np.set_printoptions(linewidth=np.inf)
        with open(path_out_log, "w") as f:
            print("--- Hr Hamiltonian : Hr ---", file=f)
            print(np.round(Hr.real, 4), file=f)
            print(file=f)

        # Estimate the B40
        Es = np.trace(I@Hr)/np.trace(I@I)
        B40r = np.trace(Hcef@Hr)/np.trace(Hcef@Hcef)

        print("----- CEF and Eshift parameters eitimated from hr.dat -----")
        print("B40 CEF parameters (jj) =", f"{B40r.real:.8f}")
        print("4f energy level=", f"{Es.real:.8f}")


##### need to generate pot.in file which deduct the 4f(j=5/2) local potential (deduct.in) #####

    print("--------------------------------------- Generate CEF Hamiltonian ---------------------------------------\n")

    # Rationalize the ls_basis and jj_basis  (~_basis_rat)
    ls_basis_rat = [(Rational(int(2*j), 2), Rational(int(2*m), 2))
                    for j, m in ls_basis]
    jj_basis_rat = [(Rational(int(2*j), 2), Rational(int(2*m), 2))
                    for j, m in jj_basis]

    Hcef_ls = np.zeros((len(ls_basis_rat), len(ls_basis_rat)), dtype=complex)
    print("Matrix size of CEF Hamiltonian represented by m,sigma basis (Hcef_ls)= ",
          Hcef_ls.shape, "\n")

   # input matrix elements of Hcef_ls (diagonal elements)
    Hcef_ls[[0, 6, 7, 13], [0, 6, 7, 13]] = 180*B40 + 180*B60
    Hcef_ls[[1, 5, 8, 12], [1, 5, 8, 12]] = -420*B40 - 1080*B60
    Hcef_ls[[2, 4, 9, 11], [2, 4, 9, 11]] = 60*B40 + 2700*B60
    Hcef_ls[[3, 10], [3, 10]] = 360*B40 - 3600*B60

   # (off diagonal elements)
    Hcef_ls[[0, 4, 6, 2, 7, 11, 13, 9], [
        4, 0, 2, 6, 11, 7, 9, 13]] = 60*np.sqrt(15)*(B40 - 21*B60)
    Hcef_ls[[1, 5, 8, 12], [5, 1, 12, 8]] = 300*B40 + 7560*B60

    # np.set_printoptions(linewidth=np.inf)
    with open(path_out_log, "a") as f:
        print("--- CEF Hamiltonian : Hcef_ls ---", file=f)
        print(np.round(Hcef_ls.real, 4), file=f)
        print(file=f)

    print("----- Check for zero in sigma != sigma' part -----")
    tol = 1e-12

    error = False
    for i, (ml1, ms1) in enumerate(ls_basis_rat):
        for j, (ml2, ms2) in enumerate(ls_basis_rat):
            if ms1 != ms2:  # スピンが異なる
                if abs(Hcef_ls[i, j]) > tol:
                    error = True
                    print(
                        "### Exsist the non-zero element for sigma != sigma' part. Please check for the input order of ls_basis ###")
                    print(f"  i={i}, j={j},  Hcef_ls = {Hcef_ls[i, j]}")

    if not error:
        print("The order of generated Hcef_ls are match to input ls_basis")

    check_hermitian(Hcef_ls, "Hcef_ls")

    print("\n----- Unitary transformation (m,sigma) → (j,m) basis : Hcef_jj -----")

    Hcef_jj = np.zeros((len(jj_basis), len(jj_basis)), dtype=complex)
    print("Matrix size of CEF Hamiltonian represented by m,sigma basis (Hcef_jj)= ",
          Hcef_jj.shape, "\n")

    for a, (j1, mu1) in tqdm(
        enumerate(jj_basis_rat),
        total=len(jj_basis_rat),
        desc="Generating Hcef_jj",
    ):
        for b, (j2, mu2) in enumerate(jj_basis_rat):

            val = 0.0+0.0j

            for i, (m1, sigma1) in enumerate(ls_basis_rat):
                C1 = cg(3, Rational(1, 2), j1, m1, sigma1, mu1).doit()

                if C1.is_zero:
                    continue

                for j, (m2, sigma2) in enumerate(ls_basis_rat):
                  #   if sigma1 != sigma2:
                  #       continue
                    C2 = cg(3, Rational(1, 2), j2, m2, sigma2, mu2).doit()

                    val += (np.conjugate(C1)*Hcef_ls[i, j]*C2).evalf()

            Hcef_jj[a, b] = val

    check_hermitian(Hcef_jj, "Hcef_jj")

    with open(path_out_log, "a") as f:
        print("--- CEF Hamiltonian : Hcef_jj ---", file=f)
        print(np.round(Hcef_jj.real, 4), file=f)
        print(file=f)

    # calculate Hcef which zero-order of 1/λ (only pic j=5/2 elements)
    Hcef_0 = Hcef_jj[:6, :6]

    print("Generateed CEF Hamiltonian which zero-order pertubation of 1/lambda → Hcef_0")
    with open(path_out_log, "a") as f:
        print("--- CEF Hamiltonian in zero-order of 1/λ: Hcef_0 ---", file=f)
        print(np.round(Hcef_0.real, 4), file=f)
        print(file=f)

    with open(path_jpot_in, "w") as f:
        f.write("# spin orb1 orb2 Re Im\n")
        for orb1 in range(6):
            for orb2 in range(6):
                val = Hcef_0[orb1, orb2]
                f.write(
                    f"{0:1d} {orb1:2d} {orb2:2d} "
                    f"{val.real: .15f} {val.imag: .15f}\n"
                )
    print(
        f"----- Standard j-j CEF Hamiltonian (Hcef_0) is written in '{path_jpot_in}' -----\n")

    # calculate Hcef which first order of 1/λ
    denominator = -(3/2+2)*so

    # pic the partial matrix <alpha|Hcef_jj|beta> and <beta|Hcef_jj|alpha>
    Hab = Hcef_jj[0:6, 6:14]
    Hba = Hcef_jj[6:14, 0:6]

    Hcef_1 = (Hab@Hba)/denominator

    print("Generateed CEF Hamiltonian which first-order pertubation of 1/lambda → Hcef_1")
    with open(path_out_log, "a") as f:
        print("--- CEF Hamiltonian in first-order of 1/λ: Hcef_1 ---", file=f)
        print(np.round(Hcef_1.real, 4), file=f)
        print(file=f)

##### need to write pot.in (include deduct part) #####

    H = Hcef_0 + Hcef_1

    if mode_material:
        H = H + Es*np.eye(len(f1_basis)) + e_f*np.eye(len(f1_basis))

    with open(path_pot_in, "w") as f:
        f.write("# spin orb1 orb2 Re Im\n")

        for orb1 in range(6):
            for orb2 in range(6):
                val = H[orb1, orb2]
                f.write(f"{0:1d} {orb1:2d} {orb2:2d} "
                        f"{val.real: .15f} {val.imag: .15f}\n")

    print(
        f"\n----- Matrix elements of CEF Hamiltonian (Hcef_0 + Hcef_1) are written in '{path_pot_in}' -----\n")

    print("--------------------------------------- Generate Coulomb interaction ---------------------------------------\n")

    intall_basis_rat = [(Rational(int(2*j), 2), Rational(int(2*m), 2))
                        for j, m in intall_basis]

    intfile = "umat.in.npy"
    umat_in = np.load(intfile)
    print(f"Reading file from DCore: {intfile}")
    print(f"Shape of U matrix: {umat_in.shape}\n")
    assert umat_in.shape == (len(intall_basis), len(
        intall_basis), len(intall_basis), len(intall_basis))

    idx_j52 = np.array([i for i, (j, _) in enumerate(
        intall_basis_rat) if j == Rational(5, 2)], dtype=int)
    idx_j72 = np.array([i for i, (j, _) in enumerate(
        intall_basis_rat) if j == Rational(7, 2)], dtype=int)
    assert idx_j52.size == 6, f"j=5/2 states in intall_basis: expected 6, got {idx_j52.size}"
    assert idx_j72.size == 8, f"j=7/2 states in intall_basis: expected 8, got {idx_j72.size}"
    umat_0 = umat_in[np.ix_(idx_j52, idx_j52, idx_j52, idx_j52)]

    print(f"Shape of U matrix which zero-order: {umat_0.shape}\n")
    assert umat_0.shape == (len(f1_basis), len(
        f1_basis), len(f1_basis), len(f1_basis))

    # writing the matrix element and basis-label of umat_0 to csv file #####
    # n52 = umat_0.shape[0]
    # Umat0_real = umat_0.real.reshape(n52 * n52, n52 * n52)
    # umat0_csv_labels = []
    # for i in range(n52):
    #     for j in range(n52):
    #         _, mi = f1_basis[i]
    #         _, mj = f1_basis[j]
    #         umat0_csv_labels.append(f"({mi:g},{mj:g})")
    # pd.DataFrame(Umat0_real, index=umat0_csv_labels, columns=umat0_csv_labels).to_csv(
    #     "umat_0_real.csv"
    # )
    # print("実部行列 (36×36) を umat_0_real.csv に出力しました。\n")

    # umat_in[i,j,k,l] = <i j|U|k l>  (intall_basis 順)
    # <α₁ α₂|U|α β> → U[α₁,α₂,α,β]  (α は j=5/2, β は j=7/2)
    # <β α|U|α₁' α₂'> → U[β,α,α₁',α₂']
    # umat_11[α₁,α₂,α₁',α₂'] = Σ_{α,β} <α₁α₂|U|αβ> <βα|U|α₁'α₂'>
    A = idx_j52
    B = idx_j72
    M = umat_in[
        A[:, None, None, None],
        A[None, :, None, None],
        A[None, None, :, None],
        B[None, None, None, :],
    ]
    # N[b1,b2,ia,jb] = U[B[jb], A[ia], A[b1], A[b2]] = <β α|U|α₁'α₂'>
    N = umat_in[
        B[None, None, None, :],
        A[None, None, :, None],
        A[:, None, None, None],
        A[None, :, None, None],
    ]

    umat_11 = np.einsum("abij,cdij->abcd", M, N, optimize=True)
    umat_11 = umat_11 / denominator
    print(f"umat_11 (j=5/2 縮約、α,β 和): shape {umat_11.shape}\n")
    assert umat_11.shape == (len(f1_basis), len(
        f1_basis), len(f1_basis), len(f1_basis))

    # <α₁ α₂|U|β₁ β₂> → U[α₁,α₂,β₁,β₂]  (β₁,β₂ は j=7/2)
    # <β₁ β₂|U|α₃ α₄> → U[β₁,β₂,α₃,α₄]
    # umat_12[α₁,α₂,α₃,α₄] = Σ_{β₁,β₂} <α₁α₂|U|β₁β₂> <β₁β₂|U|α₃α₄>
    M12 = umat_in[
        A[:, None, None, None],
        A[None, :, None, None],
        B[None, None, :, None],
        B[None, None, None, :],
    ]
    N12 = umat_in[
        B[None, None, :, None],
        B[None, None, None, :],
        A[:, None, None, None],
        A[None, :, None, None],
    ]
    umat_12 = np.einsum("abjk,cdjk->abcd", M12, N12, optimize=True)
    umat_12 = umat_12 / (2*denominator)
    print(f"umat_12 (β₁,β₂ 和、j=7/2): shape {umat_12.shape}\n")
    assert umat_12.shape == (len(f1_basis), len(
        f1_basis), len(f1_basis), len(f1_basis))

    # Hcef_jj を使った追加補正:
    # umat_cef0[α1,α2,α3,α4] = Σ_{α∈j=5/2, β∈j=7/2}
    #   <α1 α2|Hcef_jj|α β> <β α|Hcef_jj|α3 α4>
    # ただし Hcef_jj は jj_basis 順、umat は intall_basis の順なので対応付けを明示する。
    n52 = len(f1_basis)
    I52 = np.eye(n52, dtype=Hcef_jj.dtype)
    jj_index = {state: i for i, state in enumerate(jj_basis)}
    idxA_jj = np.array([jj_index[intall_basis[i]] for i in A], dtype=int)
    idxB_jj = np.array([jj_index[intall_basis[i]] for i in B], dtype=int)
    # <alpha|H|beta> in intall j=5/2,7/2 order
    H_ab = Hcef_jj[np.ix_(idxA_jj, idxB_jj)]
    H_ba = Hcef_jj[np.ix_(idxB_jj, idxA_jj)]  # <beta|H|alpha> in intall order

    # <α1 α2|H|α β> = <α2|H|β>δ_{α1,α} - <α1|H|β>δ_{α2,α}
    M_cef0 = np.einsum("bj,ai->abij", H_ab, I52) - \
        np.einsum("aj,bi->abij", H_ab, I52)
    # <β α|H|α3 α4> = <β|H|α3>δ_{α,α4} - <β|H|α4>δ_{α,α3}
    N_cef0 = np.einsum("jc,id->cdij", H_ba, I52) - \
        np.einsum("jd,ic->cdij", H_ba, I52)
    umat_cef0 = np.einsum("abij,cdij->abcd", M_cef0, N_cef0, optimize=True)
    print(f"umat_cef0 (Hcef_jj由来、α,β 和): shape {umat_cef0.shape}\n")
    assert umat_cef0.shape == (n52, n52, n52, n52)

    # 交差項: Hcef*Hint + Hint*Hcef
    # Σ_{α,β} <α1α2|Hcef_jj|αβ><βα|Hint|α3α4>
    #      +  <α1α2|Hint|αβ><βα|Hcef_jj|α3α4>
    umat_cef_mix = (
        np.einsum("abij,cdij->abcd", M_cef0, N, optimize=True)
        + np.einsum("abij,cdij->abcd", M, N_cef0, optimize=True)
    )
    print(
        f"umat_cef_mix (Hcef*Hint + Hint*Hcef): shape {umat_cef_mix.shape}\n")
    assert umat_cef_mix.shape == (n52, n52, n52, n52)

    # <α₁ α₂|Hcef_1|α₃ α₄> を 1 体 Hcef_1[α,α'] とクロネッカー δ で表現（j=5/2 の 6 軌道）
    assert Hcef_1.shape == (n52, n52)
    I52 = np.eye(n52, dtype=Hcef_1.dtype)
    umat_cef1 = (
        np.einsum("ac,bd->abcd", Hcef_1, I52)
        - np.einsum("ad,bc->abcd", Hcef_1, I52)
        + np.einsum("bd,ac->abcd", Hcef_1, I52)
        - np.einsum("bc,ad->abcd", Hcef_1, I52)
    )
    print(f"umat_cef1 (Hcef_1 の 2 体クロネッカー展開): shape {umat_cef1.shape}\n")
    assert umat_cef1.shape == (n52, n52, n52, n52)

    umat_out = umat_0 + umat_11 + umat_12 + umat_cef0 + umat_cef_mix - umat_cef1

    np.save(path_umat_out, umat_out)
    print(f"umat_out を保存しました: {path_umat_out}  shape={umat_out.shape}\n")

    print("\n------------------------------ Finish the calculation successfully ------------------------------")


if __name__ == "__main__":
    start_time = time.time()  # Started time
    main()
    end_time = time.time()    # Finished time
    elapsed = end_time - start_time
    print(f"Elapsed time: {elapsed:.4f} seconds")


##############################################################################################################################
# ToDo1 : 6*6のhr.datから"H_cef"と"単位行列"とのTraceを取って、B_40(w, x)とE_shiftを抜き出す → E_shiftだけ流用して、-H_r + E_shiftに
# ToDo2 : CEFパラメータw, xを入力してB_40(ls)から6*6のH_cefを生成
# Todo3 : Yamamura-intの変換用に、既約表現(G8a, G8b, G7c)→jj基底(j=5/2)への変換行列をinput

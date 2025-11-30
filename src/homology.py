"""
------------------------------------------------------------------------------------------------------------------------

cw2simp/src/homology.py

------------------------------------------------------------------------------------------------------------------------

This module is a simple wrapper to SageMath (module Topology) and GAP (package HAP), that we execute through the
terminal. It allows computing simplicial homology, as well as morphism induced in homology by a simplicial map.
Homology groups are computed with integral coefficients (both in SageMath and GAP), but, in SageMath, the induced
morphism is computed only with coefficients in a finite field.

Doc SageMath
Installing SageMath 10.5 in Ubuntu 22.04
    https://sagemanifolds.obspm.fr/install_ubuntu.html
Finite simplicial complexes
    https://doc.sagemath.org/html/en/reference/topology/sage/topology/simplicial_complex.html

Doc HAP
28.1-22 SimplicialMap, 28.1-23 ChainMapOfSimplicialMap
    https://gap-packages.github.io/hap/doc/chap28_mj.html#X7AC76D657C578FEE
    https://github.com/gap-packages/hap/blob/master/lib/PolyComplexes/simplicialComplexes.gi
8.1-12 TensorWithIntegersModP
    https://gap-packages.github.io/hap/doc/chap8_mj.html#X78D1062D78BE08C1
    https://github.com/gap-packages/hap/blob/3a8c95e00de1af8083d07e1655a9f63d9dc762d7/lib/Functors/tensorWithZmodP.gi#L6
11.1-18 Homology, 11.1-20 HomologyVectorSpace
    https://gap-packages.github.io/hap/doc/chap11_mj.html#X782177107A5D6D19

------------------------------------------------------------------------------------------------------------------------

Constants:
    PATH_TO_GAP
    PATH_TO_SAGE

Functions:
    get_facets_simplex_tree
    sage_homology_groups
    sage_homology_induced_morphism
    gap_homology_groups
    gap_homology_induced_morphism
    gap_cup_products
    _run_console

------------------------------------------------------------------------------------------------------------------------
"""

# Standard library imports.
import subprocess
import tempfile
import os
import sys
import time
import re
from typing import Optional

# Third-party imports.
from gudhi.simplex_tree import SimplexTree

# Local imports.
from utils import formatting_output, formatting_time_elapsed


""" Constants """


PATH_TO_SAGE = "/home/rtinarra/Documents/PythonLibraries/sage/sage/"
PATH_TO_GAP = "/home/rtinarra/Documents/PythonLibraries/gap-4.14.0/"


""" Functions """


def get_facets_simplex_tree(st: SimplexTree, pure: bool = False) -> list[list[int]]:
    """
    Extracts the facets (maximal simplices) from a given simplex tree.

    Parameters:
        st: A simplex tree object.
        pure: If True, assumes the complex is pure and extracts facets accordingly. Defaults to False.

    Returns:
        A list of facets.
    """
    if pure:
        maximal_simplices = [
            splx for splx, _ in st.get_filtration() if len(splx) == st.dimension() + 1
        ]
    else:
        nonmaximal_simplices: set[tuple[int, ...]] = set()
        for splx, _ in st.get_simplices():
            splx = tuple(sorted(splx))
            k = len(splx)
            if k >= 2:
                # Remove each vertex once(codimension-1 faces).
                for i in range(k):
                    nonmaximal_simplices.add(splx[:i] + splx[i + 1 :])

        # 3) Facets are those not marked as a face of something bigger.
        maximal_simplices = [
            tuple(sorted(splx))
            for splx, _ in st.get_simplices()
            if tuple(sorted(splx)) not in nonmaximal_simplices
        ]
        maximal_simplices = []
        for splx, _ in st.get_simplices():
            splx = sorted(splx)
            if tuple(splx) not in nonmaximal_simplices:
                maximal_simplices.append(splx)
    return maximal_simplices


def sage_homology_groups(
    facets: list[list[int]],
    verbose: bool = False,
    display_terminal_output: bool = False,
) -> str:
    """
    Computes the homology groups of a simplicial complex using SageMath.

    Args:
        facets (list): A list of facets (maximal simplices) defining the simplicial complex.
        verbose (bool, optional): If True, prints detailed information during execution. Defaults to False.
        display_terminal_output (bool, optional): If True, displays the terminal output of the SageMath script. Defaults to False.

    Returns:
        str: The homology groups of the simplicial complex as a string.
    """
    # Initial comment.
    if verbose:
        sys.stdout.write(formatting_output("Homology groups with <sage>"))
        sys.stdout.flush()  # Force immediate output
        start_time = time.time()

    # Construct the sage script.
    script = f"""\
sc = SimplicialComplex({facets})
homology_groups = sc.homology()
print("RESULT_START\\n", homology_groups, "\\nRESULT_END\\n")
quit()
    """

    # Execute the script.
    final_output = _run_console(
        script=script, system="sage", display_terminal_output=display_terminal_output
    )

    # Final comment.
    if verbose:
        elapsed_time = formatting_time_elapsed(start_time)  # noqa
        sys.stdout.write(f"{final_output}. Duration {elapsed_time}.\n")
        sys.stdout.flush()  # Force immediate output

    return final_output


def sage_homology_induced_morphism(
    facets_domain: list[list[int]],
    facets_codomain: list[list[int]],
    simplicial_map: dict[int, int],
    degree: int = 1,
    coeff_field: int = 2,
    cohomology: bool = False,
    verbose: bool = False,
    display_terminal_output: bool = False,
) -> str:
    """
    Computes the homology induced morphism of a simplicial map using SageMath. Note that during the execution of
    induced_homology_morphism, the base ring must be a field, such as "QQ" or "GF(11)".

    Args:
        facets_domain (list): A list of facets (maximal simplices) defining the domain simplicial complex.
        facets_codomain (list): A list of facets (maximal simplices) defining the codomain simplicial complex.
        simplicial_map (dict): A dictionary representing the simplicial map.
        degree (int, optional): The degree of the homology to compute. Defaults to 1.
        coeff_field (int, optional): The coefficient field for the homology computation. Defaults to 2.
        cohomology (bool, optional): Whether to compute cohomology or homology. Defaults to False (homology).
        verbose (bool, optional): If True, prints detailed information during execution. Defaults to False.
        display_terminal_output (bool, optional): If True, displays the terminal output of the SageMath script.
            Defaults to False.

    Returns:
        str: The induced homology morphism as a string.
    """
    # Initial comment.
    if verbose:
        msg = formatting_output("Induced morphism with <sage>")
        msg += f"Over Z. " if coeff_field == 0 else f"Over Z/{coeff_field}. "
        sys.stdout.write(msg)
        sys.stdout.flush()  # Force immediate output
        start_time = time.time()

    # Construct the sage script.
    script = f"""\
print("Create simplicial complexes...")
sc_domain = SimplicialComplex({facets_domain}, is_mutable=False)
sc_codomain = SimplicialComplex({facets_codomain}, is_mutable=False)
print("Create simplicial map...")
simplicial_map = Hom(sc_domain,sc_codomain)({simplicial_map})
print("Compute induced morphism...")
induced_map = simplicial_map.induced_homology_morphism(base_ring=GF({coeff_field}), cohomology={cohomology})
print("RESULT_START\\n", induced_map.to_matrix({degree}), "\\nRESULT_END\\n")
quit()
    """

    # Execute the script.
    output = _run_console(
        script=script, system="sage", display_terminal_output=display_terminal_output
    )

    # Final comment.
    if verbose:
        elapsed_time = formatting_time_elapsed(start_time)  # noqa
        sys.stdout.write(f"{output}. Duration {elapsed_time}.\n")
        sys.stdout.flush()  # Force immediate output

    return output


def gap_homology_groups(
    domain_facets: list[list[int]],
    verbose: bool = False,
    display_terminal_output: bool = False,
) -> str:
    """
    Computes the homology groups of a simplicial complex using GAP.

    Args:
        domain_facets (list): A list of facets (maximal simplices) defining the simplicial complex.
        verbose (bool, optional): If True, prints detailed information during execution. Defaults to False.
        display_terminal_output (bool, optional): If True, displays the terminal output of the GAP script. Defaults to False.

    Returns:
        str: The homology groups of the simplicial complex as a string.
    """
    # Initial comment.
    if verbose:
        sys.stdout.write(formatting_output("Homology groups with <gap>"))
        sys.stdout.flush()  # Force immediate output
        start_time = time.time()

    # Construct the GAP script.
    script = f"""
# Load package HAP for homology computations
LoadPackage("hap");;
Print("Create simplicial complex...\\n");
sc_domain := SimplicialComplex({domain_facets});
Print("Compute homology...\\n");
H := Homology(sc_domain);
Print("RESULT_START\\n", H, "\\nRESULT_END\\n");
quit;
    """

    # Execute the script.
    final_output = _run_console(
        script=script, system="gap", display_terminal_output=display_terminal_output
    )

    # Final comment.
    if verbose:
        elapsed_time = formatting_time_elapsed(start_time)
        sys.stdout.write(f"{final_output}. Duration {elapsed_time}.\n")
        sys.stdout.flush()  # Force immediate output

    return final_output


def gap_homology_induced_morphism(
    facets_domain: list[list[int]],
    facets_codomain: list[list[int]],
    simplicial_map: dict[int, int],
    degree: int = 1,
    coeff_field: int = 0,
    cohomology: bool = False,
    verbose: bool = False,
    display_terminal_output: bool = False,
) -> str:
    """
    Computes the (co)homology induced morphism of a simplicial map using GAP. The base field can be either the integers
    (coeff_field=0) or a finite field (coeff_field prime).

    Args:
        facets_domain (list): A list of facets (maximal simplices) defining the domain simplicial complex.
        facets_codomain (list): A list of facets (maximal simplices) defining the codomain simplicial complex.
        simplicial_map (dict): A dictionary representing the simplicial map.
        degree (int, optional): The degree of the homology to compute. Defaults to 1.
        coeff_field (int, optional): The coefficient field for the homology computation. Defaults to 0 (integers).
        cohomology (bool, optional): Whether to compute cohomology or homology. Defaults to False (homology).
        verbose (bool, optional): If True, prints detailed information during execution. Defaults to False.
        display_terminal_output (bool, optional): If True, displays the terminal output of the GAP script. Defaults to False.

    Returns:
        str: The induced homology morphism as a string.
    """
    # Initial comment.
    if verbose:
        msg = formatting_output("Induced morphism with <gap>")
        msg += f"Over Z. " if coeff_field == 0 else f"Over Z/{coeff_field}. "
        sys.stdout.write(msg)
        sys.stdout.flush()  # Force immediate output
        start_time = time.time()

    # Convert the simplicial map (a dict) to two lists
    simplicial_map_domain = list(simplicial_map.keys())
    simplicial_map_codomain = list(simplicial_map.values())

    # Construct the GAP script.
    script_init = f"""\
LoadPackage("hap");;

# (1) Create the simplicial complexes
Print("Create simplicial complexes...\\n");
sc_domain := SimplicialComplex({facets_domain});
sc_codomain := SimplicialComplex({facets_codomain});

# (2) Define the simplicial map
# (2.1) Define the function using record.
Print("Define simplicial map (Record)...\\n");
simp_map_domain := {simplicial_map_domain};;
simp_map_codomain := {simplicial_map_codomain};;
mappingRecord := rec();
for i in [1..Length(simp_map_domain)] do mappingRecord.(String(simp_map_domain[i])) := simp_map_codomain[i]; od;;
f := function(v) return mappingRecord.(String(v)); end;;

# (2.2) Convert to HAP simplicial map
Print("Define simplicial map (HAP)...\\n");
sm := SimplicialMap(sc_domain, sc_codomain, f);

# (3) Create a chain map
Print("Create chain map...\\n");
cm := ChainMapOfSimplicialMap(sm);"""

    script_homology_integers = f"""
# (4) Compute the induced morphism over integers
Print("Compute homology...\\n");
H := Homology(cm, {degree});
Print("RESULT_START\\n", H, "\\nRESULT_END\\n");;
quit;;"""

    script_cohomology_integers = f"""
# (4) Compute the induced morphism over integers
Print("Convert chain map to cochain map...\\n");
cm_co := HomToIntegers(cm);

Print("Compute cohomology...\\n");
H := Cohomology(cm_co, {degree});
Print("RESULT_START\\n", H, "\\nRESULT_END\\n");;
quit;;"""

    script_homology_field = f"""
# (4) Compute the induced morphism over integers modulo p
Print("Tensor the chain map...\\n");
cm := TensorWithIntegersModP(cm,{coeff_field});

Print("Compute homology vector space...\\n");
H := HomologyVectorSpace(cm, {degree});
Print("RESULT_START\\n", H, "\\nRESULT_END\\n");;
quit;;"""

    script_cohomology_field = f"""
# (4) Compute the induced morphism over integers modulo p
Print("Convert chain map to cochain map modulo p...\\n");
cm_co := HAP_HomToIntModP_ChainMap(cm,{coeff_field});

Print("Compute cohomology...\\n");
H := Cohomology(cm_co, {degree});
Print("RESULT_START\\n", H, "\\nRESULT_END\\n");;
quit;;"""

    # Decide which script to run.
    if not cohomology:
        if coeff_field == 0:
            script = script_init + script_homology_integers
        else:
            script = script_init + script_homology_field
    else:
        if coeff_field == 0:
            script = script_init + script_cohomology_integers
        if coeff_field != 0:
            script = script_init + script_cohomology_field

    # Execute the script.
    output = _run_console(
        script=script, system="gap", display_terminal_output=display_terminal_output
    )
    output = re.sub(r"^\w+", "", output)  # Remove the first word

    # Final comment.
    if verbose:
        elapsed_time = formatting_time_elapsed(start_time)  # noqa
        sys.stdout.write(f"{output}. Duration {elapsed_time}.\n")
        sys.stdout.flush()  # Force immediate output

    return output


def gap_cup_products(
    domain_facets: list[list[int]],
    verbose: bool = False,
    display_terminal_output: bool = False,
) -> str:
    """
    Computes the cup product of the first two H_2 cohomology classes of a simplicial complex using GAP.
    """
    # Initial comment.
    if verbose:
        sys.stdout.write(formatting_output("Cup products with <gap>"))
        sys.stdout.flush()  # Force immediate output
        start_time = time.time()

    # Construct the GAP script.
    script = f"""
# Load package HAP for homology computations
LoadPackage("hap");;
Print("Create simplicial complex...\\n");
sc_domain := SimplicialComplex({domain_facets});
Print("Compute cup products...\\n");
cup:=CupProduct(sc_domain);
c := cup(2,2,[1],[1]);;
Print("RESULT_START\\n", c, "\\nRESULT_END\\n");
quit;
    """

    # Execute the script.
    final_output = _run_console(
        script=script, system="gap", display_terminal_output=display_terminal_output
    )

    # Final comment.
    if verbose:
        elapsed_time = formatting_time_elapsed(start_time)  # noqa
        sys.stdout.write(f"{final_output}. Duration {elapsed_time}.\n")
        sys.stdout.flush()  # Force immediate output

    return final_output


def gap_is_manifold(
    domain_facets: list[list[int]],
    verbose: bool = False,
    display_terminal_output: bool = False,
) -> str:
    """
    Check if a given complex is a pseudo-manifold using GAP.
    """
    # Initial comment.
    if verbose:
        sys.stdout.write(formatting_output("Is manifold with <gap>"))
        sys.stdout.flush()
        start_time = time.time()

    # Construct the GAP script.
    script = f"""
# Load simpcomp.
LoadPackage("simpcomp");;

# Create complex.
sc := SC({domain_facets});
Print("RESULT_START\\n");

# Check purity.
is_pure:=SCIsPure(sc);
Print("Pure: ", is_pure, ". ");

# Check pseudo-manifold if pure.
if is_pure then
    is_pseudo_man := SCIsPseudoManifold(sc);
    Print("Pseudo-manifold: ", is_pseudo_man, ". ");
else
    is_pseudo_man := false;  # for downstream logic
    Print("Pseudo-manifold: n/a. ");
fi;

# Check manifold if pseudo-manifold.
if is_pure and is_pseudo_man then
    is_man := SCIsManifold(sc);
    Print("Manifold: ", is_man, ". ");
else
    Print("Manifold: n/a. ");
fi;

# Print f-vector.
Print("f-vector: ", SCFVector(sc), ". ");

Print("\\nRESULT_END\\n");
quit;
    """

    # Execute the script.
    final_output = _run_console(
        script=script, system="gap", display_terminal_output=display_terminal_output
    )

    # Final comment.
    if verbose:
        # Color "true" in purple.
        final_output = re.sub(r"\btrue\b", f"\033[35mtrue\033[0m", final_output)
        # Color "false" and "n/a" in red.
        final_output = re.sub(r"\bfalse\b", f"\033[91mfalse\033[0m", final_output)
        final_output = re.sub(r"\bn/a\b", f"\033[91mn/a\033[0m", final_output)
        # Print.
        elapsed_time = formatting_time_elapsed(start_time)  # noqa
        sys.stdout.write(f"{final_output} Duration {elapsed_time}.\n")
        sys.stdout.flush()

    return final_output


def _run_console(
    script: str, system: str = "gap", display_terminal_output: bool = False
) -> Optional[str]:
    """
    Executes a given script using either GAP or SageMath, capturing the output.

    Args:
        script (str): The script to be executed.
        system (str): The system to use for execution ('gap' or 'sage').
        display_terminal_output (bool, optional): If True, displays the terminal output in real-time. Defaults to False.

    Returns:
        str: The output of the script execution, extracted between 'RESULT_START' and 'RESULT_END' markers.

    Raises:
        RuntimeError: If the script execution returns a non-zero exit code.
    """
    # Write the sage script to a temporary file.
    if system == "gap":
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".g", delete=False
        ) as tmp_file:
            tmp_file.write(script)
            tmp_filename = tmp_file.name
        cmd = ["./gap", "-q", tmp_filename]  # -q tells GAP to be quiet
        path = PATH_TO_GAP
    elif system == "sage":
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".sage", delete=False
        ) as tmp_file:
            tmp_file.write(script)
            tmp_filename = tmp_file.name
        cmd = ["./sage", tmp_filename]
        path = PATH_TO_SAGE
    else:
        raise ValueError(f"In _run_console, system unknown: {system}.")

    try:
        # Build the command to run GAP.
        output = []

        # If not verbose, run the script without displaying the terminal's output, via subprocess.run.
        if not display_terminal_output:
            process = subprocess.run(
                cmd,
                cwd=path,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            if process.returncode != 0:
                raise RuntimeError(
                    f"_run_console returned an error. Return code: {process.returncode}"
                )
            output = process.stdout.strip()

        # If verbose, display the terminal's output, via subprocess.Popen.
        else:
            # Use subprocess.Popen to capture output in real time
            with subprocess.Popen(
                cmd,
                cwd=path,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            ) as process:
                for line in process.stdout:
                    print(line, end="")  # Print line
                    output.append(line)  # Save line
                process.wait()  # Wait for Sage
                if process.returncode != 0:
                    raise RuntimeError(
                        f"_run_console returned an error. Return code: {process.returncode}"
                    )
            output = "".join(output).strip()  # Join all the lines
    finally:
        os.remove(tmp_filename)

    # Get the output between the markers.
    start_marker = "RESULT_START"
    end_marker = "RESULT_END"
    start_index = output.find(start_marker)
    end_index = output.find(end_marker, start_index)
    if start_index != -1 and end_index != -1:
        # Extract the substring between the markers and strip extra whitespace.
        final_output = output[start_index + len(start_marker) : end_index].strip()
    else:
        final_output = output.strip()

    final_output = final_output.replace("\n", "")  # Remove the potential line breaks
    return final_output

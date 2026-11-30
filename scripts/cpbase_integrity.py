"""Shared guards for CPbase source miners (standard library only)."""
import math
import re

RESIDUE_METADATA_HEADER = (
    'Source_ID\tDomain_ID\tCluster_ID\tLigand_ID\treceptor_res_ids\tligand_res_ids\n'
)


def replace_whitespace_field(line, column, value):
    """Replace one generated CIF field without matching digits in other fields."""
    fields = list(re.finditer(r'\S+', line))
    start, end = fields[column].span()
    return line[:start] + value + line[end:]


def split_domain_id(source_id):
    """Split the complete final numeric suffix, including multi-digit domains."""
    source, separator, domain = source_id.rpartition('_')
    if not separator or not source or not domain.isascii() or not domain.isdecimal():
        raise ValueError(f'Expected <source>_<numeric domain>, got {source_id!r}')
    return source, domain


def validate_resid_header(path):
    """Never append six-column records to legacy five-column files."""
    from pathlib import Path
    path = Path(path)
    if path.exists() and path.stat().st_size:
        with path.open() as stream:
            if stream.readline().rstrip('\r\n') != RESIDUE_METADATA_HEADER.rstrip('\n'):
                raise ValueError(f'Incompatible residue-map header: {path}; use a new output directory')


def peptide_links(atom_array, max_distance=1.8):
    """Return validity of each adjacent residue C-N bond, in input order.

    Sequence-array adjacency alone does not imply a physical peptide bond.
    Missing/duplicate atoms, nonfinite coordinates and different chains fail.
    Residue numbering and insertion codes are retained as identity, not used as
    evidence of connectivity: PDB numbering can skip across a valid bond.
    """
    residues = []
    last_key = None
    for chain, resid, ins, name, xyz in zip(atom_array.chain_id, atom_array.res_id,
                                           atom_array.ins_code, atom_array.atom_name,
                                           atom_array.coord):
        key = (str(chain), int(resid), str(ins))
        if key != last_key:
            residues.append((key, {}))
            last_key = key
        atoms = residues[-1][1]
        if name in atoms:
            atoms[name] = None
        else:
            atoms[name] = tuple(float(x) for x in xyz)
    links = []
    for (left_key, left), (right_key, right) in zip(residues, residues[1:]):
        c, n = left.get('C'), right.get('N')
        valid = left_key[0] == right_key[0] and c is not None and n is not None
        if valid:
            distance = math.dist(c, n)
            valid = math.isfinite(distance) and 0.8 <= distance <= max_distance
        links.append(valid)
    return links

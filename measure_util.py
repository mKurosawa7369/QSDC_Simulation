


def photon_bsm(qc, qubits, clbits):
    qc.cx(qubits[0], qubits[1])
    qc.h(qubits[0])
    qc.barrier()
    qc.measure(qubits, clbits)

def measure_photons(qc, alice_all_photons, bob_all_photons, measure_bits):
    for i in range(len(alice_all_photons)):
        photon_bsm(qc, [alice_all_photons[i], bob_all_photons[i]], measure_bits[2*i:2*(i+1)])

def concat_photons(photons, scps, scp_pos, photon_pos, n, m):
    all_photon  = []
    for i in range(3*n+m):
        if i in scp_pos:
            all_photon.append(scps[scp_pos.index(i)])
        else:
            all_photon.append(photons[photon_pos.index(i)])
    return all_photon
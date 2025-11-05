from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit_aer import AerSimulator
from qiskit.result import marginal_counts
import random
from scp_util import set_scp_pos, set_scp_states, initialize_scp
from measure_util import measure_photons, concat_photons

bell_mapping = {
    '00': 'Phi',
    '01': 'Psi+',
    '10': 'Phi',
    '11': 'Psi-',
    '--': 'no-click'
}
basis_mapping = {
    '0': 'Z',
    '1': 'Z',
    '+': 'X',
    '-': 'X'
}

def make_second_electron_entanglement(N, n, m, photon_loss_prob):
    # 電子-光子エンタングルペア
    alice_electron = QuantumRegister(3*n, name='ae')
    alice_photon = QuantumRegister(3*n, name='ap')
    bob_electron = QuantumRegister(3*n, name='be')
    bob_photon = QuantumRegister(3*n, name='bp')
    # セキュリティチェック光子
    alice_scp = QuantumRegister(m, name='as')
    bob_scp = QuantumRegister(m, name='bs')
    # 光子測定用古典ビット
    alice_photon_measure = ClassicalRegister(2*(3*n + m), name='apm')

    circuit = QuantumCircuit(
        alice_electron,
        alice_photon,
        bob_electron,
        bob_photon,
        alice_scp,
        bob_scp,
        alice_photon_measure,
        )
    for i in range(3*n):
        circuit.h(alice_electron[i])
        circuit.cx(alice_electron[i], alice_photon[i])
        circuit.h(bob_electron[i])
        circuit.cx(bob_electron[i], bob_photon[i])
    alice_scp_pos, alice_photon_pos = set_scp_pos(n, m)
    bob_scp_pos, bob_photon_pos = set_scp_pos(n, m)
    alice_scp_states = set_scp_states(m)
    bob_scp_states = set_scp_states(m)
    initialize_scp(circuit, alice_scp, alice_scp_states)
    initialize_scp(circuit, bob_scp, bob_scp_states)
    alice_all_photon = concat_photons(
    alice_photon,
    alice_scp,
    alice_scp_pos,
    alice_photon_pos,
    n,
    m
    )
    bob_all_photon = concat_photons(
        bob_photon,
        bob_scp,
        bob_scp_pos,
        bob_photon_pos,
        n,
        m
    )
    measure_photons(
    circuit,
    alice_all_photon,
    bob_all_photon,
    alice_photon_measure,
    )
    simulator = AerSimulator()
    job = simulator.run(circuit, shots=1)
    result = job.result()
    counts = result.get_counts(circuit)
    alice_photon_indices = [circuit.clbits.index(bit) for bit in alice_photon_measure]
    alice_photon_counts = marginal_counts(counts, alice_photon_indices)
    alice_photon_measure_result = list(alice_photon_counts.keys())[0][::-1]
    for i in range(3*n + m):
        if random.random() < photon_loss_prob:
            alice_photon_measure_result[2*i:2*(i+1)] == '--'
    surviving_electron_states = []
    error_num = 0
    checked_num = 0
    for i in range(3*n + m):        
        measure_state = bell_mapping[alice_photon_measure_result[2*i:2*i+2]]
        # どちらもscp
        if i in alice_scp_pos and i in bob_scp_pos:
            # 正解の状態
            states = [alice_scp_states[alice_scp_pos.index(i)], bob_scp_states[bob_scp_pos.index(i)]]
            # 正解の基底
            basis = [basis_mapping[states[0]], basis_mapping[states[1]]]
            # 2つとも同じ基底ならチェックに使える
            if basis[0] == basis[1]:
                # Z基底の場合
                if basis[0] == 'Z':
                    # 00, 11なら、測定結果はPhiのはず
                    if states[0] == states[1]:
                        if measure_state in ['Psi+', 'Psi-']:
                            error_num += 1
                    else:
                        if measure_state == 'Phi':
                            error_num += 1
                else:
                    # ++, --なら、測定結果はPhi+またはPsi+のはず->Psi-ならエラー
                    if states[0] == states[1]:
                        if measure_state == 'Psi-':
                            error_num += 1
                    # +-, -+なら、測定結果はPhi-またはPsi-のはず->Psi+ならエラー
                    else:
                        if measure_state == 'Psi+':
                            error_num += 1
                checked_num += 1
        # どちらもphoton
        elif i in alice_photon_pos and i in bob_photon_pos:
            if measure_state != 'no-click':
                surviving_electron_states.append(measure_state)
    error_rate = error_num/checked_num
    if error_rate > 0.5:
        raise ValueError("Too high error rate")
    if len(surviving_electron_states) < 3*N:
        raise ValueError("Not enough remaining electrons for atoms")
    surviving_electron_states = surviving_electron_states[:3*N]
    return surviving_electron_states
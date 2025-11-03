# %%
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister, transpile
from qiskit_aer import AerSimulator
from qiskit.visualization import plot_histogram
from qiskit.result import marginal_counts
import matplotlib.pyplot as plt
import random
import numpy as np

# %%
N = 4 # メッセージの長さ
n = 15 # 準備する電子-光子ペアの数(3n)
m = 20 # scp(セキュリティチェック光子)の個数
all_photon_length = 3*n + m
if n <= N:
    raise ValueError("n must be greater than N")
send_message = np.random.randint(0, 2, size=N)
print(N, n, m, all_photon_length, send_message)

# %% [markdown]
# ### Step 1

# %%
# 原子
alice_atom = QuantumRegister(3*N, name='alice_atom')
bob_atom = QuantumRegister(3*N, name='bob_atom')
# 電子-光子エンタングルペア1
alice_electron_1 = QuantumRegister(3*n, name='alice_electron_1')
alice_photon_1 = QuantumRegister(3*n, name='alice_photon_1')
bob_electron_1 = QuantumRegister(3*n, name='bob_electron_1')
bob_photon_1 = QuantumRegister(3*n, name='bob_photon_1')
# セキュリティチェック光子1
alice_scp_1 = QuantumRegister(m, name='alice_scp_1')
bob_scp_1 = QuantumRegister(m, name='bob_scp_1')
# 電子-光子エンタングルペア2
alice_electron_2 = QuantumRegister(3*n, name='alice_electron_2')
alice_photon_2 = QuantumRegister(3*n, name='alice_photon_2')
bob_electron_2 = QuantumRegister(3*n, name='bob_electron_2')
bob_photon_2 = QuantumRegister(3*n, name='bob_photon_2')
# セキュリティチェック光子2
alice_scp_2 = QuantumRegister(m, name='alice_scp_2')
bob_scp_2 = QuantumRegister(m, name='bob_scp_2')
# 測定用の古典ビット
alice_photon_measure = ClassicalRegister(2*all_photon_length, name='alice_photon_measure')
alice_electron_measure_1 = ClassicalRegister(3*N, name='alice_electron_measure_1')
bob_electron_measure_1 = ClassicalRegister(3*N, name='bob_electron_measure_1')
bob_photon_measure = ClassicalRegister(2*all_photon_length, name='bob_photon_measure')
alice_electron_measure_2 = ClassicalRegister(3*N, name='alice_electron_measure_2')
bob_electron_measure_2 = ClassicalRegister(3*N, name='bob_electron_measure_2')
circuit = QuantumCircuit(
    alice_atom,
    bob_atom,
    alice_electron_1,
    alice_photon_1,
    bob_electron_1,
    bob_photon_1,
    alice_scp_1,
    bob_scp_1,
    alice_electron_2,
    alice_photon_2,
    bob_electron_2,
    bob_photon_2,
    alice_scp_2,
    bob_scp_2,
    alice_photon_measure,
    alice_electron_measure_1,
    bob_electron_measure_1,
    bob_photon_measure,
    alice_electron_measure_2,
    bob_electron_measure_2
    )

# %% [markdown]
# Aliceの原子を初期化

# %%
for i in range(N):
    circuit.h(alice_atom[i*3])

# %% [markdown]
# 電子-光子エンタングルペアをベル状態に初期化

# %%
for i in range(3*n):
    circuit.h(alice_electron_1[i])
    circuit.cx(alice_electron_1[i], alice_photon_1[i])
    circuit.h(bob_electron_1[i])
    circuit.cx(bob_electron_1[i], bob_photon_1[i])

# %% [markdown]
# scpを挿入する位置を決める

# %%
def set_scp_pos():
    scp_pos = random.sample(range(all_photon_length), m)
    scp_pos.sort()
    photon_pos = [i for i in range(all_photon_length) if i not in scp_pos]
    return (scp_pos, photon_pos)

# %%
alice_scp_pos_1, alice_photon_pos_1 = set_scp_pos()
bob_scp_pos_1, bob_photon_pos_1 = set_scp_pos()

# %% [markdown]
# セキュリティチェック光子(scp)をランダムに選択

# %%
basis_states = ["0", "1", "+", "-"]
def set_scp_states(scp_length):
    states = []
    for _ in range(scp_length):
        states.append(random.choice(basis_states))
    return states

# %%
alice_scp_states_1 = set_scp_states(m)
bob_scp_states_1 = set_scp_states(m)
alice_scp_states_1

# %% [markdown]
# scpを初期化

# %%
def initialize_scp(qc, qr, states):
    for i, state in enumerate(states):
        if state == "1":
            qc.x(qr[i])
        elif state == "+":
            qc.h(qr[i])
        elif state == "-":
            qc.x(qr[i])
            qc.h(qr[i])
        else:
            pass

# %%
initialize_scp(circuit, alice_scp_1, alice_scp_states_1)
initialize_scp(circuit, bob_scp_1, bob_scp_states_1)
    

# %% [markdown]
# ### Step 2

# %% [markdown]
# AliceがBobに光子を送り、Bobが測定する

# %% [markdown]
# 光子損失の確率

# %%
photon_loss_prob = 0.05

# %% [markdown]
# 2ビットずつBSMを行う関数

# %%
def photon_bsm(qc, qubits, clbits):
    for i in range(0, len(qubits), 2):
        qc.cx(qubits[i], qubits[i+1])
        qc.h(qubits[i])
    qc.barrier()
    qc.measure(qubits, clbits)

# %%
def concat_photons(photons, scps, scp_pos, photon_pos):
    all_photon  = []
    for i in range(all_photon_length):
        if i in scp_pos:
            all_photon.append(scps[scp_pos.index(i)])
        else:
            all_photon.append(photons[photon_pos.index(i)])
    return all_photon

# %%
alice_all_photon_1 = concat_photons(
    alice_photon_1,
    alice_scp_1,
    alice_scp_pos_1,
    alice_photon_pos_1,
)
bob_all_photon_1 = concat_photons(
    bob_photon_1,
    bob_scp_1,
    bob_scp_pos_1,
    bob_photon_pos_1,
)

# %%
def measure_photons(qc, all_photons, measure_bits):
    for i in range(all_photon_length):
        photon_bsm(qc, [all_photons[0][i], all_photons[1][i]], measure_bits[2*i:2*(i+1)])

    simulator = AerSimulator()
    job = simulator.run(qc, shots=1)
    result = job.result()
    counts = result.get_counts(qc)

    photon_indices = [qc.clbits.index(bit) for bit in measure_bits]
    photon_counts = marginal_counts(counts, photon_indices)
    measured_result = list(photon_counts.keys())[0][::-1]
    return measured_result

# %%
alice_photon_measure_result = measure_photons(
    circuit,
    [alice_all_photon_1, bob_all_photon_1],
    alice_photon_measure,
    )
print(alice_photon_measure_result)

# %% [markdown]
# Aliceがscpの位置及び基底を公開 

# %% [markdown]
# $\Psi$:Psi, $\Phi$:Phi

# %%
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

# %% [markdown]
# Memo: 論文ではPhiは+-を識別できないのでその時点で対応する光子を破棄とあったが、scpにおいて01 or 10を測定して　Phiが出たならば、+-に関わらずエラーとみなせるため、この場合に限りスキップしない

# %% [markdown]
# 光子損失を適用

# %%
for i in range(all_photon_length):
    if random.random() < photon_loss_prob:
        alice_photon_measure_result[2*i:2*i+2] == '--'

# %%
alice_discard_list_1 = []
bob_discard_list_1 = []
error_num = 0
checked_num = 0
for i in range(all_photon_length):        
    measure_state = bell_mapping[alice_photon_measure_result[2*i:2*i+2]]
    # どちらもscp
    if i in alice_scp_pos_1 and i in bob_scp_pos_1:
        # 正解の状態
        states = [alice_scp_states_1[alice_scp_pos_1.index(i)], bob_scp_states_1[bob_scp_pos_1.index(i)]]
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
    elif i in alice_photon_pos_1 and i in bob_photon_pos_1:
        # Phiは識別できないので失敗
        if measure_state in ['Phi', 'no-click']:
            alice_discard_list_1.append(alice_photon_pos_1.index(i))
            bob_discard_list_1.append(bob_photon_pos_1.index(i))
    else:
        if i in alice_photon_pos_1:
            alice_discard_list_1.append(alice_photon_pos_1.index(i))
        else:
            bob_discard_list_1.append(bob_photon_pos_1.index(i))

# %%
error_rate = error_num/checked_num
error_rate, error_num, checked_num

# %%
if len(bob_discard_list_1) != len(alice_discard_list_1):
    raise ValueError("Discard lists have different lengths")

# %%
alice_remain_electron_idx_1 = [i for i in range(3*n) if i not in alice_discard_list_1]
bob_remain_electron_idx_1 = [i for i in range(3*n) if i not in bob_discard_list_1]
print(len(alice_remain_electron_idx_1))
if len(alice_remain_electron_idx_1) < 3*N:
    raise ValueError("Not enough remaining electrons for atoms")

# %% [markdown]
# ### Step 3

# %% [markdown]
# 各グループで、1ビット目を制御ビット、2,3ビット目をターゲットビットとしてCNOT適用

# %%
for i in range(N):
    circuit.cx(alice_atom[i*3], alice_atom[i*3 + 1])
    circuit.cx(alice_atom[i*3], alice_atom[i*3 + 2])
circuit.barrier() # Step 3 の終了を示す

# %% [markdown]
# ### Step 4

# %% [markdown]
# ![image.png](attachment:image.png)

# %% [markdown]
# 残った電子のうち先頭3N個を使う

# %%
alice_remain_electron_idx_1 = alice_remain_electron_idx_1[:3*N]
bob_remain_electron_idx_1 = bob_remain_electron_idx_1[:3*N]

# %% [markdown]
# CNOTを適用(Aliceは原子を制御、電子をターゲット、Bobはその逆)

# %%
for i in range(3*N):
    circuit.cx(alice_atom[i], alice_electron_1[alice_remain_electron_idx_1[i]])
    circuit.cx(bob_electron_1[bob_remain_electron_idx_1[i]], bob_atom[i])

# %% [markdown]
# Aliceは電子をZ基底で測定

# %%
circuit.measure(alice_electron_1[alice_remain_electron_idx_1], alice_electron_measure_1)

# %% [markdown]
# Bobは電子をX基底で測定

# %%
circuit.h(bob_electron_1[bob_remain_electron_idx_1])
circuit.measure(bob_electron_1[bob_remain_electron_idx_1], bob_electron_measure_1)

# %%
job = simulator.run(circuit, shots=1)
result = job.result()
counts = result.get_counts(circuit)

# %%
def get_elec_measure_result(qc, counts, cr):
    indices = [qc.clbits.index(bit) for bit in cr]
    counts = marginal_counts(counts, indices)
    result = list(counts.keys())[0][::-1]
    return result

# %%
alice_electron_result_1 = get_elec_measure_result(circuit, counts, alice_electron_measure_1)
bob_electron_result_1 = get_elec_measure_result(circuit, counts, bob_electron_measure_1)

# %% [markdown]
# 各原子グループに対して、対応するAliceの電子の測定結果に
# 
# 0が含まれる -> Bobの原子には何もしない
# 
# 測定結果が1 -> Bobの対応する原子に$\sigma_x$

# %%
for i in range(3*N):
    if alice_electron_result_1[i] == '1':
        circuit.x(bob_atom[i])

# %% [markdown]
# 各原子グループに対して、対応するBobの電子の測定結果に
# 
# -(1)が偶数個 -> Aliceの原子には何もしない
# 
# -(1)が奇数個 -> Aliceの対応する原子に$\sigma_z$

# %%
minus_num = bob_electron_result_1.count('1')
if minus_num % 2 == 1:
    for i in range(3*N):
        if bob_electron_result_1[i] == '1':
            circuit.z(alice_atom[i])

# %% [markdown]
# ### Step 5

# %% [markdown]
# 再び電子-光子エンタングルペアとscpを準備する。

# %% [markdown]
# 電子-光子エンタングルペアを初期化

# %%
for i in range(3*n):
    circuit.h(alice_electron_2[i])
    circuit.cx(alice_electron_2[i], alice_photon_2[i])
    circuit.h(bob_electron_2[i])
    circuit.cx(bob_electron_2[i], bob_photon_2[i])

# %% [markdown]
# scpの位置を決める

# %%
(alice_scp_pos_2, alice_photon_pos_2) = set_scp_pos()
(bob_scp_pos_2, bob_photon_pos_2) = set_scp_pos()

# %% [markdown]
# scpの状態を決める

# %%
alice_scp_states_2 = set_scp_states(m)
bob_scp_states_2 = set_scp_states(m)

# %% [markdown]
# scpを初期化

# %%
initialize_scp(circuit, alice_scp_2, alice_scp_states_2)
initialize_scp(circuit, bob_scp_2, bob_scp_states_2)

# %% [markdown]
# ### Step 6

# %% [markdown]
# BobがAliceに光子を送り、Aliceが測定する

# %%
for i in range(all_photon_length):
    if i in alice_scp_pos_2:
        qubit_a = alice_scp_2[alice_scp_pos_2.index(i)]
    else:
        qubit_a = alice_photon_2[alice_photon_pos_2.index(i)]
    if i in bob_scp_pos_2:
        qubit_b = bob_scp_2[bob_scp_pos_2.index(i)]
    else:
        qubit_b = bob_photon_2[bob_photon_pos_2.index(i)]
    photon_bsm(circuit, [qubit_a, qubit_b], [bob_photon_measure[2*i], bob_photon_measure[2*i+1]])

# %%
simulator = AerSimulator()
job = simulator.run(circuit, shots=1)
result = job.result()
counts = result.get_counts(circuit)

# %%
photon_indices_2 = [circuit.clbits.index(bit) for bit in bob_photon_measure]
photon_counts_2 = marginal_counts(counts, photon_indices_2)
measured_result_2 = list(photon_counts_2.keys())[0][::-1]
measured_result_2

# %%
alice_all_photon_2 = concat_photons(
    alice_photon_2,
    alice_scp_2,
    alice_scp_pos_2,
    alice_photon_pos_2,
)
bob_all_photon_2 = concat_photons(
    bob_photon_2,
    bob_scp_2,
    bob_scp_pos_2,
    bob_photon_pos_2,
)

# %%
bob_photon_measure_result = measure_photons(
    circuit,
    [alice_all_photon_2, bob_all_photon_2],
    bob_photon_measure,
    )
print(bob_photon_measure_result)

# %% [markdown]
# 光子損失を適用

# %%
for i in range(all_photon_length):
    if random.random() < photon_loss_prob:
        bob_photon_measure_result[2*i:2*i+2] == '--'

# %% [markdown]
# Bobがscpの位置及び基底を公開 

# %%
alice_discard_list_2 = []
bob_discard_list_2 = []
photon_results = []
error_num = 0
checked_num = 0
for i in range(all_photon_length):
    measure_state = bell_mapping[measured_result_2[2*i:2*i+2]]
    # どちらもscp
    if i in alice_scp_pos_2 and i in bob_scp_pos_2:
        # 正解の状態
        states = [alice_scp_states_2[alice_scp_pos_2.index(i)], bob_scp_states_2[bob_scp_pos_2.index(i)]]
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
    elif i in alice_photon_pos_2 and i in bob_photon_pos_2:
        if measure_state == 'no-click':
            alice_discard_list_2.append(alice_photon_pos_2.index(i))
            bob_discard_list_2.append(bob_photon_pos_2.index(i))
        else:
            photon_results.append((i, measure_state))
    else:
        if i in alice_photon_pos_2:
            alice_discard_list_2.append(alice_photon_pos_2.index(i))
        else:
            bob_discard_list_2.append(bob_photon_pos_2.index(i))

# %%
error_rate_2 = error_num/checked_num

# %%
if len(bob_discard_list_2) != len(alice_discard_list_2):
    raise ValueError("Discard lists have different lengths")

# %%
alice_remain_electron_idx_2 = [i for i in range(3*n) if i not in alice_discard_list_2]
bob_remain_electron_idx_2 = [i for i in range(3*n) if i not in bob_discard_list_2]
print(len(alice_remain_electron_idx_2))
if len(alice_remain_electron_idx_2) < 3*N:
    raise ValueError("Not enough remaining electrons for atoms")
alice_remain_electron_idx_2 = alice_remain_electron_idx_2[:3*N]
bob_remain_electron_idx_2 = bob_remain_electron_idx_2[:3*N]

# %% [markdown]
# ### Step 7

# %% [markdown]
# 送信メッセージが1なら、Bobは自分の原子グループに$U_1$(ビット反転)を適用

# %%
for i in range(N):
    if send_message[i] == 1:
        circuit.x(bob_atom[i*3])
        circuit.x(bob_atom[i*3+1])
        circuit.x(bob_atom[i*3+2])

# %% [markdown]
# 原子の状態を電子の状態に転写

# %%
for i in range(3*N):
    circuit.cx(alice_atom[i], alice_electron_2[alice_remain_electron_idx_2[i]])
    circuit.cx(bob_electron_2[bob_remain_electron_idx_2[i]], bob_atom[i])

# %% [markdown]
# ### Step 9

# %% [markdown]
# AliceとBobは$Z_e$基底でそれぞれの電子状態を測定する

# %%
circuit.measure(alice_electron_2[alice_remain_electron_idx_2], alice_electron_measure_2)
circuit.measure(bob_electron_2[bob_remain_electron_idx_2], bob_electron_measure_2)

# %%
job = simulator.run(circuit, shots=1)
result = job.result()
counts = result.get_counts(circuit)

# %%
alice_electron_result_2 = get_elec_measure_result(circuit, counts, alice_electron_measure_2)
bob_electron_result_2 = get_elec_measure_result(circuit, counts, bob_electron_measure_2)

# %%
photon_results[:3*N], alice_electron_result_2, bob_electron_result_2

# %% [markdown]
# ![image.png](attachment:image.png)

# %%
encoded_message = []
for i in range(3*N):
    if photon_results[i][1] in ['Psi+', 'Psi-']:
        if alice_electron_result_2[i] == bob_electron_result_2[i]:
            encoded_message.append(1)
        else:
            encoded_message.append(0)
    else:
        if alice_electron_result_2[i] == bob_electron_result_2[i]:
            encoded_message.append(0)
        else:
            encoded_message.append(1)

# %%
encoded_message

# %%
planetext = []
for i in range(N):
    if sum(encoded_message[3*i:3*(i+1)]) >= 2:
        planetext.append(1)
    else:
        planetext.append(0)

# %%
planetext

# %%
send_message, planetext

# %% [markdown]
# 



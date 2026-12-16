target:
	# cm.mvsa01 s2,s1
	.insn 2, 0xad26
	# cm.mvsa01 s1,s2
	.insn 2, 0xacaa
	# cm.mva01s s2,s1
	.insn 2, 0xad66
	# cm.mva01s s1,s2
	.insn 2, 0xacea

	# cm.mvsa01 s0,s0 requires distinct destinations.
	.insn 2, 0xac22
	# cm.mva01s s1,s1 allows identical sources.
	.insn 2, 0xace6
	# cm.mvsa01 s1,s0
	.insn 2, 0xaca2

target:

	# reg_list
	cm.push {a0}, -64
	cm.pop {ra, s1}, -64
	cm.popret {ra, s2-s3}, -64
	cm.popretz {ra, s0-s10}, -112

	cm.push {ra,s0,s1},-32
	cm.pop {x1,x8,x18},32
	cm.popret {x1,x8-x9,x18,x19},32
	cm.popretz {ra-s0},16
	cm.push {ra,s0-s1-s2},-32
	cm.pop {ra,,s0},32
	cm.popret {ra,s0-},32
	cm.popretz {x1,x8-x9,},32
	cm.push {x1,x8-s1},-32
	cm.pop {x1,x8-x9,x18-x26},112

	# spimm
	cm.push {ra}, 0
	cm.pop {ra, s0}, -80
	cm.popret {ra, s0-s1}, -15
	cm.popretz {ra, s0-s11}, -165

	.text
foo:
	pwr	%l0, %psr
	pwr	%g0, %psr
	pwr	0, %psr
	pwr	-1, %psr

# Test stbar args
stbar_test:
	stbar
	stbar 0
	stbar 0x17f
	stbar #WriteCombine|#Sync|#MemIssue|#Lookaside|#StoreStore|#LoadStore|#StoreLoad|#LoadLoad
	stbar #Sync
	stbar #MemIssue
	stbar #Lookaside
	stbar #StoreStore
	stbar #LoadStore
	stbar #StoreLoad
	stbar #LoadLoad
	stbar #WriteCombine

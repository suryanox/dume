G1 := assets/g1
REPO := https://github.com/unitreerobotics/unitree_rl_gym
COMMIT := 276801e46c5d433564f24658bac64f254b7d2d4b

.PHONY: walk

walk: $(G1)/motion.pt
	uv run mjpython -m dume.motion.walk

# Fetched once, into a temporary clone that is deleted afterwards.
$(G1)/motion.pt:
	rm -rf .fetch $(G1)
	git init -q .fetch
	git -C .fetch fetch -q --depth 1 $(REPO) $(COMMIT)
	git -C .fetch checkout -q FETCH_HEAD
	mkdir -p $(G1)
	cp -R .fetch/resources/robots/g1_description/scene.xml .fetch/resources/robots/g1_description/g1_12dof.xml .fetch/resources/robots/g1_description/meshes .fetch/LICENSE $(G1)/
	cp .fetch/deploy/pre_train/g1/motion.pt $@
	rm -rf .fetch

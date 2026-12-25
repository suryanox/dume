G1 := assets/g1
REPO := https://github.com/unitreerobotics/unitree_rl_gym
COMMIT := 276801e46c5d433564f24658bac64f254b7d2d4b

DANCE := assets/dance
DANCE_REPO := https://github.com/diaskabdualiev/g1-dance-from-video
DANCE_COMMIT := 007e0b4345276763e15ebe0efc8559eb31929940
SCENE_REPO := https://github.com/unitreerobotics/unitree_rl_mjlab
SCENE_COMMIT := 9a8e1313c762e7f21ca9543950c8323a7d24e230

.PHONY: run

run: $(G1)/motion.pt $(DANCE)/motion.npz
	uv run mjpython -m dume

$(G1)/motion.pt:
	rm -rf .fetch $(G1)
	git init -q .fetch
	git -C .fetch fetch -q --depth 1 $(REPO) $(COMMIT)
	git -C .fetch checkout -q FETCH_HEAD
	mkdir -p $(G1)
	cp -R .fetch/resources/robots/g1_description/scene.xml .fetch/resources/robots/g1_description/g1_12dof.xml .fetch/resources/robots/g1_description/meshes .fetch/LICENSE $(G1)/
	cp .fetch/deploy/pre_train/g1/motion.pt $@
	rm -rf .fetch

$(DANCE)/motion.npz:
	rm -rf .fetch $(DANCE)
	mkdir -p $(DANCE)
	git init -q .fetch/scene
	git -C .fetch/scene fetch -q --depth 1 $(SCENE_REPO) $(SCENE_COMMIT)
	git -C .fetch/scene checkout -q FETCH_HEAD
	cp -R .fetch/scene/src/assets/robots/unitree_g1/xmls/. $(DANCE)/
	git init -q .fetch/policy
	git -C .fetch/policy fetch -q --depth 1 $(DANCE_REPO) $(DANCE_COMMIT)
	git -C .fetch/policy checkout -q FETCH_HEAD
	cp .fetch/policy/deploy/exported/policy.onnx .fetch/policy/LICENSE $(DANCE)/
	cp .fetch/policy/deploy/params/kairat.npz $@
	rm -rf .fetch

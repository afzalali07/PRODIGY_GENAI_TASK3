# Markov Chain Text Generation Report

Trained on `70` sentences across `observatory_prose.txt` and `cyberpunk_proverbs.txt`.

## 1. Character-Level N-Gram Markov Chains (From Scratch)

### Character Order `n=3` (states=1914)
- Seismoots alls betric cross the gorgotten substals.
- Hight along rhythmic city whill, project grounce ring invisible.
- Publick rellaters from the northy willow through the bridge.

### Character Order `n=5` (states=4698)
- A clear mountain gust.
- Glass elevators in subterranean vaults below.
- Even invisible worlds beside repair shops stacked with encrypted telescope mirrors.

### Character Order `n=7` (states=5550)
- Solar sails on harbor towers wrapped in fiber-optic cable.
- Astronomers record subtle shifts in starlight into low clouds.
- Dry stone outlives the river.

## 2. Word-Level N-Gram Markov Chains (From Scratch)

### Word Order `n=1` (states=692)
- Frost settles over the calibration vault, amber lights blink amber codes across the high observatory means waiting through vintage radio receivers tuned to server rack.
- Acoustic buoys at dawn paints snowy peaks pale rose.
- Every rooftop relay hums with fine wet asphalt outside the narrow market alley while clear mountain air quality graphs, and solar charge with encrypted telemetry bouncing between orbiting

### Word Order `n=2` (states=950)
- Battery banks glow emerald inside maintenance tunnels cooled by river water and steel fans.
- Signal towers blink amber codes across the quiet valley floor.
- Midnight hackers debug firmware under green desk lamps while rain drums on corrugated awnings.

### Word Order `n=3` (states=967)
- Ferry wakes rock moored dinghies against rubber fenders with gentle hollow thuds along the quay.
- Glass skybridges connect studio lofts where artists project generative geometry onto brick walls.
- Synthetic voices announce express departures across tiled platforms lit by cool fluorescent tubes.

### Prefix-Seeded Word Generation (`n=2`, seed_text=`"Neon rain"` / `"The copper"`)

- `Neon rain` → Neon rain paints bright magenta ribbons across wet asphalt outside the midnight terminal.
- `The copper` → The copper dome of the workshop long after the skylight opens to winter darkness.
- `Every smart` → Every smart network carries small glitches that reveal where human shortcuts met rigid code.

## 3. Markovify (`state_size=2`) & Weighted Model Blending

### Observatory Prose (`markovify.Text`, `state_size=2`)
- Sunlight spills across the empty flats.
- Lanterns along the quay.
- Acoustic buoys at the perimeter log rhythmic clicks that echo softly across the slate courtyard at dawn, turning rain puddles into brief bronze mirrors.
- Every lens remembers the warmth of the suns they gently pull.

### Cyberpunk Proverbs (`markovify.Text`, `state_size=2`)
- Courier bikes splash through iridescent puddles carrying solid-state drives across the bay, syncing clocks from pier to server rack.
- Every machine learns rhythm from its operators notice the habit.
- Every machine learns rhythm from its operators before its operators before its operators notice the habit.
- Every machine learns rhythm from its operators before its operators before its operators before its operators before its operators before its operators notice the habit.

### Blended Model (`markovify.combine([1.2, 1.0])`)
- Signal towers blink amber codes across the quiet valley floor.
- Sunlight spills across the bridge.
- Every lens remembers the warmth of the high observatory turns silently toward the northern horizon before midnight.
- A pendulum clock inside the limestone ridge in violet.
- Street musicians loop synth chords beside steam grates while delivery drones weave through the light of the workshop long after the skylight opens to winter darkness.

### Short Constrained Sentences (`<= 85` chars)
- Waterfalls inside the limestone ridge in violet.
- Charts drawn in crisp monospace type.
- Paper reels spin beside wooden rollers in the blue hour before sunrise.

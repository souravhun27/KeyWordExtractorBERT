export const SAMPLES: { title: string; tag: string; text: string }[] = [
  {
    title: "The Webb Telescope",
    tag: "Astronomy",
    text: `The James Webb Space Telescope has transformed our view of the early universe. Launched in December 2021, the infrared observatory orbits the second Lagrange point, about 1.5 million kilometres from Earth. Its gold-coated beryllium mirror, 6.5 metres across, collects light that left galaxies more than 13 billion years ago.

Astronomers were surprised to find massive, bright galaxies far earlier than models of galaxy formation predicted. Some researchers argue that star formation was more efficient in the young universe; others suspect that active galactic nuclei, powered by supermassive black holes, inflate the brightness estimates. Either way, cosmologists are revisiting assumptions about how quickly dark matter halos could gather gas and ignite stars.

Webb also studies exoplanet atmospheres. Using transmission spectroscopy, it detected carbon dioxide and sulfur dioxide in the atmosphere of WASP-39b, a hot gas giant. The sulfur dioxide is evidence of photochemistry — reactions driven by starlight — the first time such chemistry has been seen on a world beyond the solar system. Such chemical fingerprints could one day reveal biosignatures on rocky worlds orbiting red dwarf stars, although stellar flares and thin atmospheres make those targets difficult.

The telescope's sunshield, five layers of Kapton the size of a tennis court, keeps the instruments below 50 kelvin. The Mid-Infrared Instrument needs an additional cryocooler to reach 7 kelvin. Engineers spent decades solving the folding and deployment of these structures, and the project's budget grew to roughly 10 billion dollars. Critics once called it the telescope that ate astronomy; today, its images of stellar nurseries, colliding galaxies and distant quasars are among the most requested data sets in science.`,
  },
  {
    title: "How RAG systems work",
    tag: "AI Engineering",
    text: `Large language models are fluent but forgetful: their knowledge is frozen at training time and they can confidently invent facts. Retrieval-augmented generation, or RAG, addresses both problems by fetching relevant evidence at query time and placing it in the prompt, so the model answers from sources rather than from memory.

A RAG pipeline starts with ingestion. Documents are cleaned, split into chunks of a few hundred tokens, and converted into dense vector embeddings by an encoder model. Chunking strategy matters more than most teams expect: chunks that are too small lose context, while chunks that are too large dilute the relevance signal and waste the context window. Sentence-aware splitting with a small overlap is a strong default.

At query time, the user question is embedded with the same encoder and compared against the vector index using cosine similarity, typically through an approximate nearest neighbour structure such as HNSW. Pure semantic search struggles with exact identifiers, product codes and rare names, so production systems add a lexical retriever like BM25 and merge both rankings with reciprocal rank fusion. A cross-encoder reranker can then reorder the top candidates with much higher precision.

The generator receives the retrieved passages with instructions to cite them and to admit when the evidence is missing. Grounding reduces hallucination, but it does not eliminate it, which is why evaluation is essential. Teams measure retrieval quality with recall and mean reciprocal rank, and generation quality with faithfulness, answer relevance and context precision, often using another model as an automated judge.

Finally, RAG is an engineering discipline, not a single trick. Caching, query rewriting, metadata filtering, access control and latency budgets decide whether a prototype survives contact with real users.`,
  },
  {
    title: "Cities & extreme heat",
    tag: "Climate",
    text: `As heatwaves grow longer and more intense, cities are discovering that they amplify the problem. The urban heat island effect makes dense neighbourhoods several degrees hotter than surrounding countryside, because asphalt, concrete and dark rooftops absorb sunlight during the day and release it slowly at night. Air conditioners, traffic and industry add waste heat, while the lack of vegetation removes the cooling effect of evapotranspiration.

The consequences are not evenly shared. Low-income districts often have fewer trees, older housing stock and less access to air conditioning, so residents face higher rates of heat stroke, dehydration and cardiovascular stress. Night-time temperatures matter most for health: when the body cannot recover during a hot night, the risk to older adults rises sharply. Public health researchers now treat heat as one of the deadliest climate hazards, even though it rarely makes headlines the way floods or wildfires do.

Planners have a growing toolkit. Cool roofs coated with reflective paint can lower indoor temperatures and reduce electricity demand. Urban forestry programmes target the hottest blocks first, since a mature tree canopy can cool a street by several degrees through shade alone. Permeable pavements, green roofs and restored waterways help as well, and some cities have appointed chief heat officers to coordinate early warning systems, cooling centres and outreach to vulnerable residents.

None of these measures is a silver bullet. Trees need water and decades to mature, reflective surfaces can create glare, and cooling centres only help people who can reach them. The most effective strategies combine design, policy and community networks, and they treat extreme heat as a permanent condition of urban life rather than an occasional emergency.`,
  },
];

export interface EuroSATCategoryInfo {
  name: string;
  color: string;
  definition: string;
  examples: string[];
  satelliteRepresentation: string;
}

export const EUROSAT_KNOWLEDGE: Record<string, EuroSATCategoryInfo> = {
  AnnualCrop: {
    name: 'AnnualCrop',
    color: '#E6C229',
    definition:
      'Agricultural land cultivated with seasonal crops that are planted, harvested, and replanted within a single growing year.',
    examples: ['Wheat, barley, and oat fields', 'Corn (maize) and soybean plots', 'Seasonal vegetable croplands'],
    satelliteRepresentation:
      'Appears in Sentinel-2 RGB imagery as crisp geometric rectangular parcels with alternating green vegetation and exposed tan/brown soil depending on harvest cycle.',
  },
  Forest: {
    name: 'Forest',
    color: '#2E7D32',
    definition:
      'Dense, continuous tree cover composed of broadleaf, coniferous, or mixed woodland canopies.',
    examples: ['Temperate pine and spruce forests', 'Deciduous oak and beech woodlands', 'Managed timberlands'],
    satelliteRepresentation:
      'Appears as dark, richly textured deep-green canopy patches with irregular natural boundaries and shadow variation across tree crowns.',
  },
  HerbaceousVegetation: {
    name: 'HerbaceousVegetation',
    color: '#81C784',
    definition:
      'Natural or semi-natural non-woody ground cover dominated by grasses, wildflowers, shrubs, and unmanaged meadows.',
    examples: ['Wildflower meadows and steppes', 'Scrubland and heathland', 'Fallow or uncultivated natural fields'],
    satelliteRepresentation:
      'Appears as mottled, medium-to-light green or olive-brown organic textures lacking the sharp ploughing lines of managed farmland.',
  },
  Highway: {
    name: 'Highway',
    color: '#78909C',
    definition:
      'Major paved road networks, multi-lane motorways, and arterial transportation corridors.',
    examples: ['Interstate / autobahn motorways', 'Highway interchanges and overpasses', 'Primary paved trunk roads'],
    satelliteRepresentation:
      'Appears as narrow, straight or gently curving grey/charcoal linear ribbons cutting across surrounding rural or suburban terrain.',
  },
  Industrial: {
    name: 'Industrial',
    color: '#D81B60',
    definition:
      'Large-scale commercial, manufacturing, logistics, and utility zones built for production or distribution.',
    examples: ['Factories and manufacturing plants', 'Logistics warehouses and shipping yards', 'Power substations and depots'],
    satelliteRepresentation:
      'Appears as large, bright white, silver, or metallic rectangular roofs surrounded by wide concrete aprons, loading bays, and parking lots.',
  },
  Pasture: {
    name: 'Pasture',
    color: '#AEEA00',
    definition:
      'Managed grassland enclosed and maintained primarily for livestock grazing or hay production.',
    examples: ['Cattle and sheep grazing paddocks', 'Fenced rural meadows', 'Managed hayfields'],
    satelliteRepresentation:
      'Appears as smooth, uniform bright-green or yellow-green fields bounded by hedgerows or fences, smoother than Forest and less segmented than AnnualCrop.',
  },
  PermanentCrop: {
    name: 'PermanentCrop',
    color: '#FB8C00',
    definition:
      'Perennial agricultural plantings that remain in place across multiple years rather than being replanted annually.',
    examples: ['Vineyards', 'Olive and citrus groves', 'Apple and stone-fruit orchards'],
    satelliteRepresentation:
      'Appears as evenly spaced parallel rows or dotted grid textures over warm tan/green soil, reflecting tree or vine row spacing.',
  },
  Residential: {
    name: 'Residential',
    color: '#8E24AA',
    definition:
      'Human settlement zones dominated by housing, neighborhood streets, gardens, and low-to-medium-rise buildings.',
    examples: ['Suburban housing subdivisions', 'Towns and village neighborhoods', 'Dense urban residential blocks'],
    satelliteRepresentation:
      'Appears as high-frequency mosaic patterns combining red/grey rooftops, narrow street grids, driveways, and small green yard patches.',
  },
  River: {
    name: 'River',
    color: '#0288D1',
    definition:
      'Natural flowing inland freshwater channels, streams, and riparian corridors.',
    examples: ['Meandering lowland rivers', 'Wide navigable waterways', 'Braided river channels and banks'],
    satelliteRepresentation:
      'Appears as winding, continuous dark-blue or teal curvilinear bands often bordered by riparian vegetation or sandbars.',
  },
  SeaLake: {
    name: 'SeaLake',
    color: '#01579B',
    definition:
      'Large open bodies of standing or marine water, including seas, coastal bays, reservoirs, and natural lakes.',
    examples: ['Coastal ocean waters', 'Large freshwater lakes', 'Man-made reservoirs and estuaries'],
    satelliteRepresentation:
      'Appears as broad, homogeneous dark-navy or deep-blue regions with very low visible surface reflectance and minimal internal texture.',
  },
};

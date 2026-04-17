"""
geolocation/hashtag_geo.py — Disaster Hashtag → GPS Lookup
============================================================
WHAT THIS DOES:
  Many disaster tweets use event-specific hashtags like #KeralaFloods.
  These are VERY reliable location signals — we hardcode a dictionary
  of known disaster hashtags → (lat, lon) coordinates.

WHY RELIABLE:
  If a tweet has #KeralaFloods, we KNOW it's about Kerala (south India).
  This is more reliable than NLP-based location extraction from noisy text.
  Confidence: 0.85 in our geo-fusion priority system.

COVERAGE:
  We cover all major events present in CrisisNLP and HumAID datasets,
  plus other major global disasters for general use.
"""

from typing import Optional, Tuple, Dict


# ── Hashtag → (lat, lon, location_name) ──────────────────────
# Format: "hashtag_lowercase": (latitude, longitude, "Human-readable name")
# All coordinates are (lat, lon) in decimal degrees.

HASHTAG_GEO_DB: Dict[str, Tuple[float, float, str]] = {
    
    # ══ INDIA ════════════════════════════════════════════════
    "keralaflood":       (10.8505, 76.2711, "Kerala, India"),
    "keralafloods":      (10.8505, 76.2711, "Kerala, India"),
    "kerala2018":        (10.8505, 76.2711, "Kerala, India"),
    "keralaflood2018":   (10.8505, 76.2711, "Kerala, India"),
    "keralarains":       (10.8505, 76.2711, "Kerala, India"),
    "chennaifloods":     (13.0827, 80.2707, "Chennai, Tamil Nadu, India"),
    "chennairains":      (13.0827, 80.2707, "Chennai, Tamil Nadu, India"),
    "chennaifloods2015": (13.0827, 80.2707, "Chennai, Tamil Nadu, India"),
    "mumbairains":       (19.0760, 72.8777, "Mumbai, India"),
    "uttarakhandflood":  (30.0668, 79.0193, "Uttarakhand, India"),
    "uttarakhandfloods": (30.0668, 79.0193, "Uttarakhand, India"),
    "indiaflood":        (20.5937, 78.9629, "India"),
    "indiafloods":       (20.5937, 78.9629, "India"),
    "assamfloods":       (26.2006, 92.9376, "Assam, India"),
    "odishaflood":       (20.9517, 85.0985, "Odisha, India"),
    "biharfloods":       (25.0961, 85.3131, "Bihar, India"),
    
    # ══ NEPAL ════════════════════════════════════════════════
    "nepalearthquake":   (28.3949, 84.1240, "Nepal"),
    "nepal2015":         (28.3949, 84.1240, "Nepal"),
    "kathmanduearthquake": (27.7172, 85.3240, "Kathmandu, Nepal"),
    "earthquakenepal":   (28.3949, 84.1240, "Nepal"),
    "nepalquake":        (28.3949, 84.1240, "Nepal"),
    "nepalfloods":       (28.3949, 84.1240, "Nepal"),
    
    # ══ PAKISTAN ═════════════════════════════════════════════
    "pakistanfloods":    (30.3753, 69.3451, "Pakistan"),
    "pakfloods":         (30.3753, 69.3451, "Pakistan"),
    "flood2022pakistan": (30.3753, 69.3451, "Pakistan"),
    "pakistanflood2022": (30.3753, 69.3451, "Pakistan"),
    "sindhfloods":       (26.0669, 68.7730, "Sindh, Pakistan"),
    "balochistan":       (29.5697, 66.4000, "Balochistan, Pakistan"),
    
    # ══ BANGLADESH ═══════════════════════════════════════════
    "bangladeshflood":   (23.6850, 90.3563, "Bangladesh"),
    "bangladeshfloods":  (23.6850, 90.3563, "Bangladesh"),
    "sylhetfloods":      (24.8949, 91.8687, "Sylhet, Bangladesh"),
    
    # ══ PHILIPPINES ══════════════════════════════════════════
    "typhoonondon":      (12.8797, 121.7740, "Philippines"),
    "haiyantyphoon":     (11.2453, 124.9975, "Visayas, Philippines"),
    "haiyan":            (11.2453, 124.9975, "Philippines"),
    "typhoonhaiyan":     (11.2453, 124.9975, "Philippines"),
    "yolanda":           (11.2453, 124.9975, "Philippines"),
    "typhoongoni":       (12.8797, 121.7740, "Philippines"),
    "typhoonvamco":      (12.8797, 121.7740, "Philippines"),
    
    # ══ USA ══════════════════════════════════════════════════
    "harveyflood":       (29.7604, -95.3698, "Houston, Texas, USA"),
    "hurricaneharvey":   (29.7604, -95.3698, "Houston, Texas, USA"),
    "harvey":            (29.7604, -95.3698, "Houston, Texas, USA"),
    "irmaflorida":       (25.7617, -80.1918, "Florida, USA"),
    "hurricaneirma":     (25.7617, -80.1918, "Florida, USA"),
    "hurricanemaría":    (18.2208, -66.5901, "Puerto Rico, USA"),
    "mariapuertorico":   (18.2208, -66.5901, "Puerto Rico, USA"),
    "hurricanemaria":    (18.2208, -66.5901, "Puerto Rico, USA"),
    "puertoricohurricane": (18.2208, -66.5901, "Puerto Rico, USA"),
    "californiafire":    (36.7783, -119.4179, "California, USA"),
    "cafire":            (36.7783, -119.4179, "California, USA"),
    "campfire":          (39.8098, -121.7700, "Paradise, California, USA"),
    "woolseyfire":       (34.1710, -118.8370, "Malibu, California, USA"),
    "katrina":           (29.9511, -90.0715, "New Orleans, Louisiana, USA"),
    "hurricanekatrina":  (29.9511, -90.0715, "New Orleans, Louisiana, USA"),
    
    # ══ HAITI ════════════════════════════════════════════════
    "haitiearthquake":   (18.9712, -72.2852, "Haiti"),
    "haiti2010":         (18.9712, -72.2852, "Haiti"),
    "haitiquake":        (18.9712, -72.2852, "Haiti"),
    "haiti2021":         (18.9712, -72.2852, "Haiti"),
    "haitiearthquake2010": (18.9712, -72.2852, "Haiti"),
    
    # ══ AUSTRALIA ════════════════════════════════════════════
    "australiafires":    (-25.2744, 133.7751, "Australia"),
    "australiabushfires":(-25.2744, 133.7751, "Australia"),
    "nswfires":          (-33.8688, 151.2093, "New South Wales, Australia"),
    "victoriafires":     (-37.8136, 144.9631, "Victoria, Australia"),
    "australiaflood":    (-27.4698, 153.0251, "Queensland, Australia"),
    "qldflood":          (-27.4698, 153.0251, "Queensland, Australia"),
    
    # ══ INDONESIA ════════════════════════════════════════════
    "indonesiaearthquake": (-0.7893, 113.9213, "Indonesia"),
    "sulawesiearthquake": (-1.4300, 120.0000, "Sulawesi, Indonesia"),
    "palutsunami":       (-0.9020, 119.8707, "Palu, Sulawesi, Indonesia"),
    "lombok":            (-8.6500, 116.3244, "Lombok, Indonesia"),
    
    # ══ JAPAN ════════════════════════════════════════════════
    "japan311":          (38.3220, 141.0000, "Tohoku, Japan"),
    "tohokuearthquake":  (38.3220, 141.0000, "Tohoku, Japan"),
    "fukushima":         (37.4213, 141.0329, "Fukushima, Japan"),
    "japantsunami":      (38.3220, 141.0000, "Japan"),
    "kumamotoearthquake": (32.8032, 130.7079, "Kumamoto, Japan"),
    
    # ══ SYRIA / MIDDLE EAST ══════════════════════════════════
    "syriarefugees":     (34.8021, 38.9968, "Syria"),
    "syriacrisis":       (34.8021, 38.9968, "Syria"),
    "syriafloods":       (34.8021, 38.9968, "Syria"),
    "yemencrisis":       (15.5527, 48.5164, "Yemen"),
    "yemenwar":          (15.5527, 48.5164, "Yemen"),
    "beirutexplosion":   (33.8938, 35.5018, "Beirut, Lebanon"),
    
    # ══ AFRICA ═══════════════════════════════════════════════
    "cycloneidai":       (-19.8436, 34.8389, "Mozambique"),
    "mozambiqueflood":   (-18.6657, 35.5296, "Mozambique"),
    "somaliafamine":     (5.1521, 46.1996, "Somalia"),
    "ethiopiadrought":   (9.1450, 40.4897, "Ethiopia"),
    "libyaflood":        (32.8872, 13.1913, "Libya"),
    "libyafloods2023":   (32.8872, 13.1913, "Libya"),
    
    # ══ EUROPE ═══════════════════════════════════════════════
    "europeflood":       (51.1657, 10.4515, "Germany/Europe"),
    "germanyflood":      (50.1109, 8.6821, "Germany"),
    "belgiumfloods":     (50.5039, 4.4699, "Belgium"),
    "turkeyearthquake":  (38.9637, 35.2433, "Turkey"),
    "kahramanmaras":     (37.5858, 36.9371, "Kahramanmaraş, Turkey"),
    "turkeysyriaearthquake": (37.5, 37.0, "Turkey/Syria border"),
    
    # ══ GENERIC DISASTER HASHTAGS ════════════════════════════
    "floodrelief":       (20.0, 77.0, "India (generic)"),   # Mostly India floods
    "disasterrelief":    (0.0, 0.0, "Unknown"),              # No specific location
    "emergencyrelief":   (0.0, 0.0, "Unknown"),
    "rescueoperation":   (0.0, 0.0, "Unknown"),
}


class HashtagGeocoder:
    """
    Looks up known disaster hashtags in the database and returns coordinates.
    
    Confidence: 0.85 (very reliable for known events, as listed above).
    """
    
    def lookup(self, hashtags: list) -> Optional[Dict]:
        """
        Given a list of hashtag strings, return coordinates for the first match.
        
        Args:
            hashtags: List of hashtag strings WITHOUT the # symbol.
                      Example: ["KeralaFloods", "rescue", "flood2018"]
        
        Returns:
            Dict with lat, lon, location_name, confidence, source
            OR None if no matching hashtag found.
        """
        for tag in hashtags:
            # Normalize: lowercase, strip spaces and # symbols
            clean_tag = tag.lower().strip().lstrip("#")
            
            if clean_tag in HASHTAG_GEO_DB:
                lat, lon, name = HASHTAG_GEO_DB[clean_tag]
                
                # Skip if we only have a generic (0, 0) coordinate
                if lat == 0.0 and lon == 0.0:
                    continue
                
                return {
                    "lat":           lat,
                    "lon":           lon,
                    "location_name": name,
                    "confidence":    0.85,
                    "source":        f"hashtag_lookup:{clean_tag}",
                }
        
        return None  # No matching hashtag found
    
    def get_all_known_events(self) -> list:
        """Return list of all event hashtags we know about."""
        return sorted(HASHTAG_GEO_DB.keys())


# ── Quick test ────────────────────────────────────────────────
if __name__ == "__main__":
    geocoder = HashtagGeocoder()
    
    test_cases = [
        ["KeralaFloods", "flood", "rescue"],          # Should match Kerala
        ["HarveyFlood", "Houston", "rescue"],          # Should match Houston
        ["NepaleEarthquake", "help"],                  # Misspelled — no match
        ["nepal2015", "disaster"],                     # Should match Nepal
        ["random", "tweet", "nosuchhashtag"],          # No match
        ["typhoonhaiyan", "philippines"],              # Should match Philippines
        ["KERALAFLOOD"],                               # Uppercase — should still match
    ]
    
    print("HashtagGeocoder Demo")
    print("=" * 60)
    print(f"Total known hashtags: {len(HASHTAG_GEO_DB)}")
    
    for tags in test_cases:
        result = geocoder.lookup(tags)
        print(f"\nHashtags: {tags}")
        if result:
            print(f"  → {result['location_name']}")
            print(f"     lat={result['lat']:.4f}, lon={result['lon']:.4f}")
            print(f"     source: {result['source']}")
        else:
            print("  → No match")

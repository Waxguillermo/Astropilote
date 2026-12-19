# Third-Party Data Sources & Licenses

AstroPilote's source code is licensed under the **MIT License** (see [LICENSE](LICENSE)).
External astronomical datasets are **not redistributed inside this Git repository**; they are fetched at build/runtime by the user and remain subject to their respective licenses:

| Source | Usage | License | Attribution / Link |
| :--- | :--- | :--- | :--- |
| **OpenNGC** | Deep-sky object astrometry, magnitudes, angular sizes, constellations (`NGC.csv`, `addendum.csv`) | **CC BY-SA 4.0** | Mattia Verga — https://github.com/mattiaverga/OpenNGC |
| **English Wikipedia** | Curated observing & astrophotography articles retrieved via MediaWiki API | **CC BY-SA 4.0** | Wikipedia Contributors — https://en.wikipedia.org |
| **Open-Meteo** | Hourly nighttime cloud cover, cloud layers, wind, humidity, temperature & dew point | **CC BY 4.0** | https://open-meteo.com |
| **OpenStreetMap / Nominatim** | Place-name geocoding (rate-limited `>= 1.05s`) | **ODbL 1.0** | © OpenStreetMap contributors — https://nominatim.openstreetmap.org |
| **ASTAP / Astrometry.net** *(optional)* | External local/cloud blind plate-solving adapters invoked only if installed/configured by the user | Respective upstream licenses | https://www.hnsky.org/astap.htm · https://nova.astrometry.net |

select
    station_id,
    cast(reading_date as date) as reading_date,
    temp_c,
    round(temp_c * 9 / 5 + 32, 2) as temp_f,
    rain_mm > 0 as is_rainy
from raw.readings

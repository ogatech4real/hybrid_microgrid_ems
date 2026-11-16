"""Create a verified Polar NSRDB hourly CSV download request.

Key and email supplied by the local researcher; never committed or printed.
"""
from __future__ import annotations
import argparse
import os
from urllib.parse import urlencode

API = 'https://developer.nlr.gov/api/nsrdb/v2/solar/nsrdb-polar-v4-0-0-download.csv'
SHAGELUK_LAT = 62.65537035
SHAGELUK_LON = -159.53059767

def request_url(year:int, email:str, key:str, lat=SHAGELUK_LAT, lon=SHAGELUK_LON)->str:
    if year not in range(2013, 2024):
        raise ValueError('Polar V4 API documentation currently lists 2013–2023')
    if '@' not in email or not key:
        raise ValueError('Valid research email and NLR API key required')
    args={'api_key':key,'wkt':f'POINT({lon} {lat})',
          'attributes':'ghi,dni,dhi,air_temperature,wind_speed,surface_albedo',
          'names':str(year),'interval':'60','utc':'true','leap_day':'true',
          'email':email,'affiliation':'Academic research','reason':'Microgrid resource adequacy research'}
    return API+'?'+urlencode(args)

def main():
    p=argparse.ArgumentParser(description='Download official polar weather data on your own computer')
    p.add_argument('--year',type=int,default=2022)
    p.add_argument('--out',default='data/external/shageluk_nsrdb_polar_2022.csv')
    args=p.parse_args()
    key=os.getenv('NLR_API_KEY');email=os.getenv('NLR_EMAIL')
    if not key or not email:
        raise SystemExit('Set NLR_API_KEY and NLR_EMAIL environment variables locally. Do not send your key in chat.')
    from pathlib import Path
    from urllib.request import urlopen
    target=Path(args.out);target.parent.mkdir(parents=True,exist_ok=True)
    try:
        with urlopen(request_url(args.year,email,key),timeout=150) as r:
            payload=r.read()
    except Exception as exc:
        raise SystemExit(f'Download unsuccessful ({type(exc).__name__}). Try the official NSRDB portal or email delivery.') from exc
    if not (payload.startswith(b'Year,') or b'\nYear,Month,Day,Hour,Minute,' in payload[:8000]):
        raise SystemExit('Response was not an NSRDB CSV (service may have returned an error). File not saved.')
    target.write_bytes(payload)
    print('Saved official solar CSV:',target)

if __name__=='__main__':main()

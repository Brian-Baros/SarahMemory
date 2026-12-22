/** S21 synthetic weather fronts. Random-looking, deterministic by simulation tick and region. No real weather data. */
export const WORLD_WEATHER = ['clear','cloudy','rain','storm'] as const;
export function sampleRegionalWeather(tick:number,region=0){
 if(!Number.isSafeInteger(tick)||tick<0||tick>1e9||!Number.isInteger(region)||region<0||region>2)throw new RangeError('Invalid weather coordinates');
 const front=Math.floor((tick+region*7)/24),season=Math.floor(tick/480)%4;
 let h=Math.imul(front+1,0x9e3779b9)^Math.imul(region+17,0x85ebca6b);h=Math.imul(h^(h>>>16),0x7feb352d);h=Math.imul(h^(h>>>15),0x846ca68b);const roll=((h^(h>>>16))>>>0)%100;
 const wet=[27,22,19,25][season],storm=5;const kind=roll<storm?3:roll<wet?2:roll<wet+29?1:0;
 const rain=kind===3?12+region*2:kind===2?5+region*2:0;
 return {kind,name:WORLD_WEATHER[kind],rain,cover:[.12,.65,.85,1][kind],precipitation:kind===3?1:kind===2?.58:0,front};
}

/** Nine visual biomes share the civilization clock, independent of legacy utility weather. */
export function sampleZoneWeather(tick:number,zone:number){
 if(!Number.isSafeInteger(zone)||zone<1||zone>25||!Number.isSafeInteger(tick)||tick<0||tick>1e9)throw new RangeError('Invalid zone weather coordinates');
 if(zone===5)return {...sampleRegionalWeather(tick),zone,snow:false,temperature:18+8*Math.sin((Math.floor(tick/480)%4)*Math.PI/2)};
 const season=Math.floor(tick/480)%4,front=Math.floor((tick+zone*7)/24);
 let h=Math.imul(front+1,0x9e3779b9)^Math.imul(zone+17,0x85ebca6b);h=Math.imul(h^(h>>>16),0x7feb352d);h=Math.imul(h^(h>>>15),0x846ca68b);const roll=((h^(h>>>16))>>>0)%100;
 const wet=[12, 9, 57, 65, 27, 40, 34, 45, 30, 10, 11, 26, 62, 48, 18, 53, 75, 30, 58, 30, 38, 48, 55, 62, 25][zone-1],storm=zone===2?2:5,kind=roll<storm?3:roll<wet?2:roll<wet+25?1:0;
 const temperature=[34, 30, -8, 25, 18, 10, 20, 22, 18, 38, 29, 27, -17, -12, 31, 6, 29, 16, 19, 18, 20, 23, 18, 25, 19][zone-1]+[0,6,1,-6][season]+(roll%7-3);
 return {zone,kind,name:WORLD_WEATHER[kind],rain:kind===3?12:kind===2?5:0,cover:[.12,.65,.85,1][kind],precipitation:kind===3?1:kind===2?.58:0,front,snow:temperature<=0&&kind>=2,temperature};
}

/** R12: deterministic west-to-east synthetic weather fronts; no real weather predictions. */
export const WORLD_WEATHER=['clear','cloudy','rain','storm'] as const;
export const WEATHER_GRID=[[36,10,11,12,13,14,43],[37,15,1,2,3,16,44],[38,17,4,5,6,18,45],[39,19,7,8,9,20,46],[40,21,22,23,24,25,47],[41,26,27,28,29,30,48],[42,31,32,33,34,35,49]] as const;
const locations=new Map<number,[number,number]>();WEATHER_GRID.forEach((row,z)=>row.forEach((id,x)=>locations.set(id,[x,z])));
const wetness=[12, 9, 57, 65, 27, 40, 34, 45, 30, 10, 11, 26, 62, 48, 18, 53, 75, 30, 58, 30, 38, 48, 55, 62, 25, 58, 52, 62, 55, 55, 60, 62, 68, 65, 62, 32, 30, 32, 35, 73, 62, 65, 55, 32, 38, 36, 51, 60, 65];
const temperatures=[34, 30, -8, 25, 18, 10, 20, 22, 18, 38, 29, 27, -17, -12, 31, 6, 29, 16, 19, 18, 20, 23, 18, 25, 19, 26, 27, 21, 24, 20, 22, 21, 15, 19, 20, 20, 20, 19, 24, 27, 21, 19, 9, 20, 18, 22, 23, 23, 19];
const hash=(front:number,row:number)=>{let h=Math.imul(front+1,0x9e3779b9)^Math.imul(row+17,0x85ebca6b);h=Math.imul(h^(h>>>16),0x7feb352d);h=Math.imul(h^(h>>>15),0x846ca68b);return ((h^(h>>>16))>>>0)%100;};
export function sampleZoneWeather(tick:number,zone:number){
 if(!Number.isSafeInteger(zone)||zone<1||zone>49||!Number.isSafeInteger(tick)||tick<0||tick>1e9)throw new RangeError('Invalid zone weather coordinates');
 const [x,z]=locations.get(zone)!,season=Math.floor(tick/600)%4,front=Math.floor((tick+(6-x)*24)/96),roll=hash(front,z),wet=Math.min(95,Math.max(4,wetness[zone-1]+[8,0,4,-4][season]));
 const storm=zone===2?2:season===1?9:5,kind=roll<storm?3:roll<wet?2:roll<wet+25?1:0;
 const temperature=temperatures[zone-1]+[0,10,1,-10][season]+roll%7-3;
 const snow=temperature<=0&&kind>=2,wind=3+roll%9+(kind===3?18:kind===2?6:0),fog=kind!==3&&wet>=45&&roll%11===0,heat=temperature>=40,cold=temperature<=-15;
 return {zone,kind,name:WORLD_WEATHER[kind],rain:kind===3?12:kind===2?5:0,cover:[.12,.65,.85,1][kind],precipitation:kind===3?1:kind===2?.58:0,front,snow,temperature,season,wind,fog,heat,cold,condition:snow?'snow':fog?'fog':heat?'heatwave':cold?'cold spell':WORLD_WEATHER[kind]};
}
export function sampleRegionalWeather(tick:number,region=0){
 if(!Number.isSafeInteger(tick)||tick<0||tick>1e9||!Number.isInteger(region)||region<0||region>2)throw new RangeError('Invalid weather coordinates');
 return sampleZoneWeather(tick,[5,17,9][region]);
}

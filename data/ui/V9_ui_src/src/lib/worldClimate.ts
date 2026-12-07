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

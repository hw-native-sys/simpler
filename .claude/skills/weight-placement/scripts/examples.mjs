import {placementEngine} from '../assets/ledger.mjs';

const {split, scales} = placementEngine();
const matrix = (id, shape, axis, owners, dtype) => ({
  id, axes:['N','K'], shape, dtype, source:'Model fixture',
  rule:axis ? 'K columns' : 'N rows', shards:split(shape,axis,owners)
});
const start = {id:'start',group:'Input',title:'Initial layout',reason:'Reserve the platform region once.'};
const end = {id:'capacity',group:'Output and capacity',title:'Capacity',reason:'Compare each core against its local limit.'};

export function dense() {
  const table = matrix('embedding',[10,4],0,[2,0,1],'BF16');
  return {
    topology:[{name:'Die',columns:3,cores:[0,1,2]}],
    capacity:128, reserve:16, alignment:8, addresses:'trial',
    coverage:'Static weights and one scratch buffer. Code and stack sizes unknown.',
    steps:[start,
      {id:'embed',group:'Input',title:'Embedding',reason:'Distribute vocabulary rows with a wider last shard.',tensors:[table]},
      {id:'proj',group:'L0',title:'Projection',graph:'layer-0.proj',
       reason:'Scatter the embedding across K. Sum partial projections across K.',
       tensors:[matrix('L0.proj',[4,4],1,[2,0,1],'FP16')]},
      {id:'head',group:end.group,title:'LM Head',reason:'Read the original table in place.',reuse:['embedding']},
      {id:'scratch',group:end.group,title:'Runtime',reason:'One shared scratch window per core.',
       tensors:[{...matrix('scratch',[3,8],0,[0,1,2],'U8'),category:'Runtime'}]},end]
  };
}

export function moe() {
  const routed = matrix('L0.expert.0',[4,5],0,[9,2],'FP4');
  const shared = matrix('L1.shared',[4,5],0,[2,9],'FP8');
  return {
    topology:[{name:'A',columns:2,cores:[2,5]},{name:'B',columns:2,cores:[7,9]}],
    capacity:28,reserve:4,alignment:4,addresses:'trial',
    coverage:'One local routed shard group and a shared projection. Other expert outputs are external. Weights only.',
    steps:[start,
      {id:'route',group:'L0',title:'Routed expert',reason:'Shard by output row to keep activation local.',
       tensors:[routed,scales(routed,1,4)]},
      {id:'shared',group:'L1',title:'Shared expert',reason:'Use the same two owners for local reads.',
       tensors:[shared,scales(shared,1,4)]},end],
    candidates:[{name:'Move shared projection',maps:{shared:[5,2,9,7]},
      cost:'Send inputs to the other pair. Validate group membership and transfers before deployment.'}]
  };
}

export function sparse() {
  const part=(id,offset)=>({
    id,group:'Layer',title:id,reason:'Read the local block.',
    tensors:[{...matrix(id,[1,40],0,[0],'U8'),shards:[{owner:0,slice:[[0,1],[0,40]],offset}]}]
  });
  return {topology:[{name:'Die',columns:2,cores:[0,1]}],capacity:100,reserve:0,
    alignment:1,addresses:'deployment',layoutSource:'Fixture offsets',coverage:'Two static blocks.',
    steps:[start,part('A',0),part('B',80),end],
    candidates:[{name:'Move B',maps:{B:[1,0]},cost:'Transfer input to Core 1.'}]};
}

export function packed() {
  const spec=moe();
  for(const shard of spec.steps[1].tensors[0].shards){
    shard.storageDtype='U8';
    shard.physical=[2,3];
  }
  return spec;
}

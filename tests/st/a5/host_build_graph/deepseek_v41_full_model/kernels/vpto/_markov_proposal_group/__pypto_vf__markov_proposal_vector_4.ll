; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32)

declare <64 x i32> @llvm.hivm.vmuls.u.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)

declare <256 x i1> @llvm.hivm.vcmp.eq.s.z.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <256 x i1> @llvm.hivm.pand.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vcmin.s.x.v64i32(<64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vdup.z.v64i32(<64 x i32>, <256 x i1>, i32)

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__markov_proposal_vector_4(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr i32, ptr addrspace(6) %0, i64 26112
  br label %4

4:                                                ; preds = %aivscope.latch, %2
  %5 = phi i64 [ %32, %aivscope.latch ], [ 0, %2 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %33

7:                                                ; preds = %4
  %8 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %9 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %10 = trunc i64 %1 to i32
  %11 = icmp sgt i32 %10, 0
  %12 = select i1 %11, i32 %10, i32 0
  %13 = icmp ult i32 %12, 64
  %14 = select i1 %13, i32 %12, i32 64
  %15 = call { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32 %14)
  %16 = extractvalue { <256 x i1>, i32 } %15, 0
  %17 = extractvalue { <256 x i1>, i32 } %15, 1
  %18 = call <256 x i1> @llvm.hivm.pset.b32(i32 6)
  %19 = call <64 x i32> @llvm.hivm.vmuls.u.x.v64i32(<64 x i32> %9, i32 16, <256 x i1> %8)
  %20 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 2147483647, <256 x i1> %8, i32 1)
  %21 = call <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6) %3, <64 x i32> %19, <256 x i1> %16)
  %22 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %19, i32 8, <256 x i1> %8)
  %23 = bitcast <64 x i32> %21 to <64 x float>
  %24 = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %23, <256 x i1> %16)
  %25 = call <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6) %3, <64 x i32> %22, <256 x i1> %16)
  %26 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %24, <256 x i1> %8, i32 1)
  %27 = call <256 x i1> @llvm.hivm.vcmp.eq.s.z.v64f32(<64 x float> %23, <64 x float> %26, <256 x i1> %8)
  %28 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %27, <256 x i1> %16, <256 x i1> %8)
  %29 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %25, <64 x i32> %20, <256 x i1> %28)
  %30 = call <64 x i32> @llvm.hivm.vcmin.s.x.v64i32(<64 x i32> %29, <256 x i1> %16)
  %31 = call <64 x i32> @llvm.hivm.vdup.z.v64i32(<64 x i32> %30, <256 x i1> %8, i32 1)
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %31, ptr addrspace(6) %0, i32 0, i32 2, i32 0, <256 x i1> %18)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %7
  %32 = add i64 %5, 1
  br label %4, !llvm.loop !1

33:                                               ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}

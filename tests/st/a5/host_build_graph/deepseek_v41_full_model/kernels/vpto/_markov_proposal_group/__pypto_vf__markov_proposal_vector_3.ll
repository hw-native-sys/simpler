; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)

declare <256 x i1> @llvm.hivm.vcmp.eq.s.z.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vcmin.s.x.v64i32(<64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vdup.z.v64i32(<64 x i32>, <256 x i1>, i32)

declare void @llvm.hivm.mem.bar.vld.vst()

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vst()

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf__markov_proposal_vector_3(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr i32, ptr addrspace(6) %0, i64 6464
  %4 = getelementptr i32, ptr addrspace(6) %0, i64 26112
  br label %5

5:                                                ; preds = %aivscope.latch, %2
  %6 = phi i64 [ %38, %aivscope.latch ], [ 0, %2 ]
  %7 = icmp slt i64 %6, 1
  br i1 %7, label %8, label %39

8:                                                ; preds = %5
  %9 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 5)
  %11 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 2147483647, <256 x i1> %9, i32 1)
  br label %12

12:                                               ; preds = %15, %8
  %13 = phi i64 [ %36, %15 ], [ 0, %8 ]
  %14 = icmp slt i64 %13, %1
  br i1 %14, label %15, label %37

15:                                               ; preds = %12
  %16 = mul i64 %13, 64
  %17 = mul i64 %16, 4
  %18 = getelementptr i8, ptr addrspace(6) %0, i64 %17
  %19 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %18, i32 0, i32 0, i32 0)
  %20 = mul i64 %16, 4
  %21 = getelementptr i8, ptr addrspace(6) %3, i64 %20
  %22 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %21, i32 0, i32 0, i32 0)
  %23 = mul i64 %13, 16
  %24 = call <64 x float> @llvm.hivm.vcmax.s.x.v64f32(<64 x float> %19, <256 x i1> %9)
  %25 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %24, <256 x i1> %9, i32 1)
  %26 = call <256 x i1> @llvm.hivm.vcmp.eq.s.z.v64f32(<64 x float> %19, <64 x float> %25, <256 x i1> %9)
  %27 = bitcast <64 x float> %25 to <64 x i32>
  %28 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %22, <64 x i32> %11, <256 x i1> %26)
  %29 = call <64 x i32> @llvm.hivm.vcmin.s.x.v64i32(<64 x i32> %28, <256 x i1> %9)
  %30 = call <64 x i32> @llvm.hivm.vdup.z.v64i32(<64 x i32> %29, <256 x i1> %9, i32 1)
  call void @llvm.hivm.mem.bar.vld.vst()
  %31 = mul i64 %23, 4
  %32 = getelementptr i8, ptr addrspace(6) %4, i64 %31
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %27, ptr addrspace(6) %32, i32 0, i32 2, i32 0, <256 x i1> %10)
  %33 = add i64 %23, 8
  call void @llvm.hivm.mem.bar.vst.vst()
  %34 = mul i64 %33, 4
  %35 = getelementptr i8, ptr addrspace(6) %4, i64 %34
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %30, ptr addrspace(6) %35, i32 0, i32 2, i32 0, <256 x i1> %10)
  call void @llvm.hivm.mem.bar.vv.all()
  %36 = add i64 %13, 1
  br label %12

37:                                               ; preds = %12
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %37
  %38 = add i64 %6, 1
  br label %5, !llvm.loop !1

39:                                               ; preds = %5
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}

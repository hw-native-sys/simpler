; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6), i32, i32, i32)

declare <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsel.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare void @llvm.hivm.mem.bar.vld.vst()

declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vst()

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf__markov_proposal_vector_2(ptr addrspace(6) %0, i64 %1, i32 %2) #0 {
  %4 = getelementptr i32, ptr addrspace(6) %0, i64 6464
  %5 = getelementptr float, ptr addrspace(6) %0, i64 26112
  br label %6

6:                                                ; preds = %aivscope.latch, %3
  %7 = phi i64 [ %49, %aivscope.latch ], [ 0, %3 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %50

9:                                                ; preds = %6
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %11 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 %2, i32 0)
  br label %12

12:                                               ; preds = %42, %9
  %13 = phi i64 [ %47, %42 ], [ 0, %9 ]
  %14 = icmp slt i64 %13, %1
  br i1 %14, label %15, label %48

15:                                               ; preds = %12
  %16 = mul i64 %13, 64
  %17 = mul i64 %13, 256
  %18 = mul i64 %16, 4
  %19 = getelementptr i8, ptr addrspace(6) %0, i64 %18
  %20 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %19, i32 0, i32 0, i32 0)
  %21 = mul i64 %16, 4
  %22 = getelementptr i8, ptr addrspace(6) %4, i64 %21
  %23 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %22, i32 0, i32 0, i32 0)
  br label %24

24:                                               ; preds = %30, %15
  %25 = phi i16 [ %41, %30 ], [ 0, %15 ]
  %26 = phi <64 x float> [ %39, %30 ], [ %20, %15 ]
  %27 = phi <64 x i32> [ %37, %30 ], [ %11, %15 ]
  %28 = phi <64 x i32> [ %40, %30 ], [ %23, %15 ]
  %29 = icmp slt i16 %25, 4
  br i1 %29, label %30, label %42

30:                                               ; preds = %24
  %31 = sext i16 %25 to i64
  %32 = mul i64 %31, 64
  %33 = add i64 %17, %32
  %34 = mul i64 %33, 4
  %35 = getelementptr i8, ptr addrspace(6) %5, i64 %34
  %36 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %35, i32 0, i32 0, i32 0)
  %37 = call <64 x i32> @llvm.hivm.vadds.s.x.v64i32(<64 x i32> %27, i32 64, <256 x i1> %10)
  %38 = call <256 x i1> @llvm.hivm.vcmp.gt.s.z.v64f32(<64 x float> %36, <64 x float> %26, <256 x i1> %10)
  %39 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %36, <64 x float> %26, <256 x i1> %38)
  %40 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %27, <64 x i32> %28, <256 x i1> %38)
  %41 = add i16 %25, 1
  br label %24

42:                                               ; preds = %24
  call void @llvm.hivm.mem.bar.vld.vst()
  %43 = mul i64 %16, 4
  %44 = getelementptr i8, ptr addrspace(6) %0, i64 %43
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %26, ptr addrspace(6) %44, i32 0, i32 2, i32 0, <256 x i1> %10)
  call void @llvm.hivm.mem.bar.vst.vst()
  %45 = mul i64 %16, 4
  %46 = getelementptr i8, ptr addrspace(6) %4, i64 %45
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %28, ptr addrspace(6) %46, i32 0, i32 2, i32 0, <256 x i1> %10)
  call void @llvm.hivm.mem.bar.vv.all()
  %47 = add i64 %13, 1
  br label %12

48:                                               ; preds = %12
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %48
  %49 = add i64 %7, 1
  br label %6, !llvm.loop !1

50:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}

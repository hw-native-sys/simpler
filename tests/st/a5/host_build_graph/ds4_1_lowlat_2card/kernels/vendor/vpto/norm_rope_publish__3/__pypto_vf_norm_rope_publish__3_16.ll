; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <64 x float> @llvm.hivm.vdups.z.v64f32(float, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vsel.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float>, float, <256 x i1>)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_norm_rope_publish__3_16(ptr addrspace(6) %0) #0 {
  %2 = getelementptr float, ptr addrspace(6) %0, i64 6336
  br label %3

3:                                                ; preds = %aivscope.latch, %1
  %4 = phi i64 [ %52, %aivscope.latch ], [ 0, %1 ]
  %5 = icmp slt i64 %4, 1
  br i1 %5, label %6, label %53

6:                                                ; preds = %3
  %7 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %8 = getelementptr float, ptr addrspace(6) %2, i64 0
  %9 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 4)
  %11 = call <64 x float> @llvm.hivm.vdups.z.v64f32(float 0.000000e+00, <256 x i1> %7, i32 1)
  br label %12

12:                                               ; preds = %44, %6
  %13 = phi i16 [ %50, %44 ], [ 0, %6 ]
  %14 = phi ptr addrspace(6) [ %49, %44 ], [ %8, %6 ]
  %15 = icmp slt i16 %13, 4
  br i1 %15, label %16, label %51

16:                                               ; preds = %12
  %17 = sext i16 %13 to i64
  %18 = mul i64 %17, 512
  br label %19

19:                                               ; preds = %23, %16
  %20 = phi i16 [ %43, %23 ], [ 0, %16 ]
  %21 = phi <64 x float> [ %42, %23 ], [ %11, %16 ]
  %22 = icmp slt i16 %20, 4
  br i1 %22, label %23, label %44

23:                                               ; preds = %19
  %24 = sext i16 %20 to i64
  %25 = mul i64 %24, 64
  %26 = add i64 %18, %25
  %27 = add i64 %26, 256
  %28 = mul i64 %26, 4
  %29 = getelementptr i8, ptr addrspace(6) %0, i64 %28
  %30 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %29, i32 0, i32 0, i32 0)
  %31 = mul i64 %27, 4
  %32 = getelementptr i8, ptr addrspace(6) %0, i64 %31
  %33 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %32, i32 0, i32 0, i32 0)
  %34 = trunc i64 %24 to i32
  %35 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %34, <256 x i1> %7, i32 1)
  %36 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %30, <64 x float> %30, <256 x i1> %7)
  %37 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %33, <64 x float> %33, <256 x i1> %7)
  %38 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v64i32(<64 x i32> %9, <64 x i32> %35, <256 x i1> %7)
  %39 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %36, <64 x float> %37, <256 x i1> %7)
  %40 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %39, <256 x i1> %7)
  %41 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %40, <256 x i1> %7, i32 1)
  %42 = call <64 x float> @llvm.hivm.vsel.v64f32(<64 x float> %41, <64 x float> %21, <256 x i1> %38)
  %43 = add i16 %20, 1
  br label %19

44:                                               ; preds = %19
  %45 = call <64 x float> @llvm.hivm.vcadd.s.x.v64f32.v64f32(<64 x float> %21, <256 x i1> %10)
  %46 = call <64 x float> @llvm.hivm.vdup.z.v64f32(<64 x float> %45, <256 x i1> %7, i32 1)
  %47 = call <64 x float> @llvm.hivm.vmuls.s.x.v64f32(<64 x float> %46, float 0x3F60000000000000, <256 x i1> %7)
  %48 = call <64 x float> @llvm.hivm.vadds.s.x.v64f32(<64 x float> %47, float 0x3EB0C6F7A0000000, <256 x i1> %7)
  %49 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64f32(<64 x float> %48, ptr addrspace(6) %14, i32 256, i32 2, i32 1, <256 x i1> %7)
  %50 = add i16 %13, 1
  br label %12

51:                                               ; preds = %12
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %51
  %52 = add i64 %4, 1
  br label %3, !llvm.loop !1

53:                                               ; preds = %3
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
